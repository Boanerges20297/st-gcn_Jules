import sys
import argparse
import os
sys.path.append(os.getcwd())
import json
import pickle
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial.distance import cdist
from math import radians, cos, sin, asin, sqrt
import re
import unicodedata
import logging
import tempfile
import time

from src.core.occurrence_integrity import (
    collect_mysql_ids,
    deduplicate_mysql_rows,
    normalize_mysql_id,
    sanitize_death_count,
)
from src.core.cvli_source_canonical import multi_victim_event_flags
from src.core.fortaleza_bairros import (
    canonicalize_fortaleza_bairro,
    load_official_fortaleza_bairros,
)

def haversine(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1 
    dlat = lat2 - lat1 
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    return 2 * 6371 * asin(sqrt(a))

# --- CONFIGURAÇÃO DE CAMINHOS ISM ---
DATA_DIR = 'data/raw'
BAIRROS_FILE = os.path.join(DATA_DIR, 'bairros_centros_latlong.json')
FACCOES_FILE = os.path.join(DATA_DIR, 'inteligencia_faccoes.csv')
# Usar a base consolidada CSV conforme novo fluxo, ou fallback pro JSON
OCORRENCIAS_FILE = os.path.join(DATA_DIR, 'dados_status_ocorrencias_gerais_ENRIQUECIDO.csv')
if not os.path.exists(OCORRENCIAS_FILE):
    OCORRENCIAS_FILE = os.path.join(DATA_DIR, 'dados_status_ocorrencias_gerais_ENRIQUECIDO.json')

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

# O enriquecimento climático histórico fica restrito ao período suportado pela
# base/modelo. Datas fora da janela continuam no tensor, mas sem clima.
CLIMATE_START_DATE = pd.Timestamp('2022-01-01')
CLIMATE_END_DATE = pd.Timestamp('2026-12-31')

RMF_OFFICIAL = [
    'AQUIRAZ', 'BEBERIBE', 'CASCAVEL', 'CAUCAIA', 'CHOROZINHO', 'EUSEBIO', 
    'GUAIUBA', 'HORIZONTE', 'ITAITINGA', 'MARACANAU', 'MARANGUAPE', 'PACAJUS', 
    'PACATUBA', 'PARACURU', 'PINDORETAMA', 'SAO GONCALO DO AMARANTE', 
    'SAO LUIS DO CURU', 'TRAIRI'
]

SUBDIVISION_TO_CITY = {
    'GUADALAJARA': 'CAUCAIA', 'GUAJERU': 'CAUCAIA', 'INDUSTRIAL': 'CAUCAIA',
    'IPARANA': 'CAUCAIA', 'MARECHAL RONDON': 'CAUCAIA', 'PARQUE ALBANO': 'CAUCAIA',
    'PARQUE SOLEDADE': 'CAUCAIA', 'ALTO ALEGRE': 'MARACANAU', 'CIDADE NOVA': 'MARACANAU',
    'URUCUTUBA': 'CAUCAIA'
}

def normalize_text(text):
    if not isinstance(text, str): return ""
    return unicodedata.normalize('NFKD', text).encode('ASCII', 'ignore').decode('ASCII').upper().strip()

def clean_name(n):
    n = normalize_text(n)
    merges = ['CONJUNTO CEARA', 'PRAIA DO FUTURO', 'VILA MANOEL SATIRO', 'ALTO ALEGRE', 'EDSON QUEIROZ', 'JOSE WALTER']
    for m in merges:
        if m in n: return m
    n = re.sub(r'\s+[IVXLCDM]+$', '', n)
    n = re.sub(r'\s+\d+$', '', n)
    n = n.strip()
    return SUBDIVISION_TO_CITY.get(n, n)


def sanitize_qtd_mortes(value, event_type):
    """CVLI sem qtd_mortes explícita ainda representa pelo menos uma morte."""
    return sanitize_death_count(value, event_type)


def resolve_occurrence_location(bairro, cidade):
    """Fora de Fortaleza, prioriza a cidade para evitar colisão com bairros homônimos da capital."""
    if normalize_text(cidade) == 'FORTALEZA':
        canonical_bairro = canonicalize_fortaleza_bairro(bairro)
        if canonical_bairro:
            return canonical_bairro

    bairro_clean = clean_name(bairro)
    cidade_clean = clean_name(cidade)

    if cidade_clean == 'FORTALEZA':
        # Mantém os 121 bairros oficiais como domínio fechado.  A tentativa
        # ocorre antes de clean_name, que historicamente colapsava I/II.
        return bairro_clean or cidade_clean
    if cidade_clean:
        return cidade_clean
    return bairro_clean

def update_geo_streets_cache(df):
    """
    Verifica se existem novas coordenadas de CVLI no dataframe e as mapeia para o cache de ruas.
    """
    import time
    try:
        from geopy.geocoders import Nominatim
    except ImportError:
        logging.warning("⚠️ geopy não encontrado. Pulando atualização do cache de ruas.")
        return

    cache_path = 'data/geo_streets_cache.json'
    streets_data = []
    cache_coords = {}
    
    if os.path.exists(cache_path):
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                streets_data = json.load(f)
                # Indexar por coordenadas arredondadas (3 casas = ~110m)
                cache_coords = {(round(float(c['lat']), 3), round(float(c['lng']), 3)): c for c in streets_data}
        except: pass

    # Filtrar CVLIs na janela de 30 dias
    df_cvli = df[df['tipo'].str.lower() == 'cvli'].copy()
    if 'latitude' not in df_cvli.columns or 'longitude' not in df_cvli.columns:
        return
    if not df_cvli.empty and 'data' in df_cvli.columns:
        cutoff = df_cvli['data'].max() - pd.Timedelta(days=30)
        df_cvli = df_cvli[df_cvli['data'] >= cutoff]
        logging.info(f"⏱️ Cache de ruas: janela 30 dias ({cutoff.date()} a {df_cvli['data'].max().date()}) — {len(df_cvli)} CVLIs.")
        
    df_cvli['lat_r'] = pd.to_numeric(df_cvli['latitude'], errors='coerce').round(3)
    df_cvli['lng_r'] = pd.to_numeric(df_cvli['longitude'], errors='coerce').round(3)
    df_cvli = df_cvli.dropna(subset=['lat_r', 'lng_r'])
    
    unique_coords = df_cvli[['lat_r', 'lng_r']].drop_duplicates()
    
    new_found = 0
    geolocator = Nominatim(user_agent="report_preview_auto_update")
    
    logging.info(f"🌐 Verificando novas coordenadas para o cache de ruas ({len(unique_coords)} pontos únicos)...")
    
    for _, row in unique_coords.iterrows():
        lat, lng = row['lat_r'], row['lng_r']
        if (lat, lng) not in cache_coords:
            try:
                time.sleep(1) # Respeitar rate limit do OSM
                location = geolocator.reverse(f"{lat}, {lng}", exactly_one=True)
                if location and location.raw and 'address' in location.raw:
                    addr = location.raw['address']
                    rua = addr.get('road', addr.get('pedestrian', addr.get('path', addr.get('suburb', ''))))
                    bairro = addr.get('suburb', addr.get('neighbourhood', addr.get('city_district', '')))
                    cidade = addr.get('city', addr.get('town', addr.get('municipality', '')))
                    
                    if rua and len(rua) > 2:
                        entry = {
                            'rua': rua.upper(),
                            'bairro': bairro.upper() if bairro else '',
                            'cidade': cidade.upper() if cidade else '',
                            'lat': lat,
                            'lng': lng,
                            'ocorrencias': 1,
                            'source': 'auto_update'
                        }
                        streets_data.append(entry)
                        cache_coords[(lat, lng)] = entry
                        new_found += 1
                        logging.info(f"📍 Nova rua mapeada: {rua} ({bairro})")
            except Exception as e:
                logging.warning(f"Erro ao geocodificar {lat}, {lng}: {e}")
                
    if new_found > 0:
        # Recalcular ocorrências totais no cache para os pontos que temos no DF
        cluster_counts = df_cvli.groupby(['lat_r', 'lng_r']).size().to_dict()
        for (lt, lg), count in cluster_counts.items():
            if (lt, lg) in cache_coords:
                # Atualizamos para o maior valor (histórico vs atual)
                cache_coords[(lt, lg)]['ocorrencias'] = max(int(count), cache_coords[(lt, lg)].get('ocorrencias', 0))

        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(streets_data, f, ensure_ascii=False, indent=4)
        logging.info(f"✅ Cache de ruas atualizado: {len(streets_data)} logradouros mapeados.")

def _committed_mysql_ids(enriched_csv_path):
    """Somente o CSV consolidado comprova incorporação; o JSON é um lote pendente."""
    if not os.path.exists(enriched_csv_path):
        return set()
    frame = pd.read_csv(
        enriched_csv_path, dtype={'id': 'string', 'id_evento': 'string'},
        low_memory=False,
    )
    if 'id' not in frame.columns:
        raise ValueError("CSV consolidado sem coluna id; reconciliação MySQL interrompida.")
    frame = deduplicate_mysql_rows(frame)
    return collect_mysql_ids(frame['id'])


def _write_mysql_batch(json_path, json_data):
    """Troca o lote apenas depois de serializá-lo integralmente."""
    directory = os.path.dirname(json_path)
    os.makedirs(directory, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', encoding='utf-8', dir=directory, suffix='.tmp', delete=False,
        ) as stream:
            temporary_path = stream.name
            json.dump(json_data, stream, ensure_ascii=False, indent=4)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, json_path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.remove(temporary_path)


def check_and_download_mysql_data():
    """
    Reconcilia IDs com o CSV consolidado e baixa linhas ainda não incorporadas.
    """
    import pymysql
    import decimal
    import datetime
    from dotenv import load_dotenv
    load_dotenv()

    json_path = os.path.join('data', 'raw', 'dados_status.json')
    enriched_csv_path = os.path.join('data', 'raw', 'dados_status_ocorrencias_gerais_ENRIQUECIDO.csv')
    committed_ids = _committed_mysql_ids(enriched_csv_path)
    max_local_id = max((int(value) for value in committed_ids), default=0)
    logging.info(f"ID máximo incorporado no ENRIQUECIDO.csv: {max_local_id}")
            
    host = os.getenv('MYSQL_HOST', '').replace('"', '')
    port = int(os.getenv('MYSQL_PORT', '3306').replace('"', ''))
    user = os.getenv('MYSQL_USER', '').replace('"', '')
    password = os.getenv('MYSQL_PASSWORD', '').replace('"', '')
    database = os.getenv('MYSQL_DATABASE', '').replace('"', '')
    
    if not host or not user or not database:
        raise RuntimeError("Configurações de conexão MySQL incompletas; sincronização interrompida.")
        
    try:
        conn = pymysql.connect(
            host=host,
            port=port,
            user=user,
            password=password,
            database=database,
            charset='utf8mb4',
            cursorclass=pymysql.cursors.DictCursor
        )
        try:
            with conn.cursor() as cursor:
                # Não inferir lacunas pela sequência numérica: IDs ausentes no
                # próprio banco (exclusões/auto_increment) não são dados a baixar.
                cursor.execute("SELECT id FROM dados_status ORDER BY id")
                db_ids = set()
                for row in cursor.fetchall():
                    row_id = normalize_mysql_id(row['id'])
                    if row_id is None:
                        raise ValueError("MySQL retornou uma linha sem id.")
                    db_ids.add(row_id)
                max_db_id = max((int(value) for value in db_ids), default=0)
                logging.info(f"ID máximo no banco de dados MySQL: {max_db_id}")
                
                missing_ids = sorted(db_ids - committed_ids, key=int, reverse=True)
                if missing_ids:
                    gaps = sum(int(value) <= max_local_id for value in missing_ids)
                    logging.info(f"Baixando {len(missing_ids)} IDs não incorporados ({gaps} lacunas históricas).")
                    rows = []
                    for offset in range(0, len(missing_ids), 1000):
                        batch_ids = missing_ids[offset:offset + 1000]
                        placeholders = ', '.join(['%s'] * len(batch_ids))
                        cursor.execute(
                            f"SELECT * FROM dados_status WHERE id IN ({placeholders}) ORDER BY id DESC",
                            tuple(int(value) for value in batch_ids),
                        )
                        rows.extend(cursor.fetchall())
                    downloaded = deduplicate_mysql_rows(pd.DataFrame(rows, dtype=object))
                    if 'id' not in downloaded or collect_mysql_ids(downloaded['id']) != set(missing_ids):
                        raise RuntimeError("Download MySQL incompleto; lote anterior preservado.")
                    rows = downloaded.to_dict('records')
                    
                    formatted_rows = []
                    for row in rows:
                        formatted_row = {}
                        for k, v in row.items():
                            if v is None:
                                formatted_row[k] = None
                            elif isinstance(v, (int, float, decimal.Decimal)):
                                formatted_row[k] = str(v)
                            elif isinstance(v, datetime.timedelta):
                                total_seconds = int(v.total_seconds())
                                hours = total_seconds // 3600
                                minutes = (total_seconds % 3600) // 60
                                seconds = total_seconds % 60
                                formatted_row[k] = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
                            elif isinstance(v, datetime.datetime):
                                formatted_row[k] = v.isoformat(sep=' ')
                            elif isinstance(v, datetime.date):
                                formatted_row[k] = v.strftime('%Y-%m-%d')
                            elif isinstance(v, datetime.time):
                                formatted_row[k] = v.strftime('%H:%M:%S')
                            elif isinstance(v, bytes):
                                formatted_row[k] = v.decode('utf-8', errors='ignore')
                            else:
                                formatted_row[k] = str(v)
                        formatted_rows.append(formatted_row)
                    
                    json_data = [
                        {"type": "header", "version": "5.1.3", "comment": "Export to JSON plugin for PHPMyAdmin"},
                        {"type": "database", "name": database},
                        {
                            "type": "table",
                            "name": "dados_status",
                            "database": database,
                            "data": formatted_rows
                        }
                    ]
                    
                    _write_mysql_batch(json_path, json_data)
                    logging.info(f"Sucesso! {len(formatted_rows)} registros salvos em {json_path}")
                    return True
                else:
                    logging.info("Nenhum dado novo encontrado no MySQL.")
        finally:
            conn.close()
    except Exception as e:
        logging.error(f"Erro ao consultar banco de dados MySQL: {e}")
        raise
    return False

def process_ism_data(
    sync_mysql: bool = False,
    update_geo_cache: bool = False,
    fortaleza_node_mode: str = 'top40',
    processed_dir: str | None = None,
    occurrences_file: str | None = None,
):
    """Rebuild local dos tensores, com sincronizações caras somente por opt-in."""
    logging.info("🚀 Iniciando Rebuild ISM com Inteligência Territorial Atualizada...")
    mode_sizes = {'top40': 40, 'top60': 60, 'top40_plus20_recent': 60, 'all_official': 121}
    if fortaleza_node_mode not in mode_sizes:
        raise ValueError(f"Modo Fortaleza inválido: {fortaleza_node_mode}. Use um de {sorted(mode_sizes)}.")
    # Qualquer malha experimental fica isolada do tensor promovido em produção.
    if processed_dir is None:
        processed_dir = (
            'data/processed' if fortaleza_node_mode == 'top40'
            else os.path.join('data', 'processed', 'experiments', fortaleza_node_mode)
        )
    elif fortaleza_node_mode != 'top40' and os.path.normpath(processed_dir) == os.path.normpath('data/processed'):
        raise ValueError(
            f"A malha {fortaleza_node_mode} não pode substituir os tensores operacionais em data/processed; "
            'escolha um diretório experimental separado.'
        )

    occurrence_source = occurrences_file or OCORRENCIAS_FILE
    if fortaleza_node_mode == 'all_official' and not occurrences_file:
        audit_report = os.path.join(
            'research', 'official_geography_audit_20261206', 'report.json'
        )
        if not os.path.isfile(audit_report):
            raise ValueError(
                'O modo all_official exige uma fonte de ocorrências auditada explicitamente '
                'ou um relatório de auditoria geográfica para a fonte canônica.'
            )
    
    # Sincronização e merge podem processar milhares de registros e usar APIs
    # externas. Um rebuild normal só usa os dados já consolidados localmente.
    if sync_mysql:
        try:
            if check_and_download_mysql_data():
                logging.info("Disparando scripts/merge_new_data.py para mesclar os novos dados...")
                import subprocess
                merge_script = os.path.join('scripts', 'merge_new_data.py')
                if os.path.exists(merge_script):
                    subprocess.run([sys.executable, merge_script, os.path.join('data', 'raw', 'dados_status.json')], check=True)
                    logging.info("Merge finalizado. O script de merge disparou a execução subsequente de data_processing.py.")
                    return
                raise FileNotFoundError("Script scripts/merge_new_data.py não encontrado.")
        except Exception as e:
            logging.error(f"Erro na extração MySQL automática: {e}")
            raise
    else:
        logging.info("⏭️ Sincronização MySQL ignorada (use --sync-mysql para executá-la).")


    
    # 0. Carregar Inteligência de Facções
    faccoes_dict = {}
    if os.path.exists(FACCOES_FILE):
        df_fac = pd.read_csv(FACCOES_FILE)
        for _, row in df_fac.iterrows():
            loc = clean_name(str(row['local']))
            faccoes_dict[loc] = {
                'faction': str(row['faccao_predominante']).upper(),
                'grau': float(row.get('grau_dominio', 0.5))
            }
        logging.info(f"Inteligência carregada: {len(faccoes_dict)} territórios.")
    
    # 1.1 Carregar Dados da Tropa (Intencionalidade e Amenização)
    TROPA_FILE = 'data/raw/ocorrencias_tropa_limpo_fortaleza.csv'
    df_t = pd.DataFrame()
    if os.path.exists(TROPA_FILE):
        try:
            df_t = pd.read_csv(TROPA_FILE, low_memory=False, encoding="utf-8-sig")
            # Formula de Intencionalidade conforme ChampionChallenger/Sentinela V3
            PESO_NATUREZA = {
                'APREENSAO DE ARMA DE FOGO': 15.0, 'PORTE ILEGAL ART 14': 12.0,
                'TRAFICO DE DROGAS': 8.0, 'APREENSAO DE DROGAS': 6.0,
                'APREENSAO DE ENTORPECENTES': 6.0, 'MANDADO DE PRISAO': 4.0,
                'MANDADO EM ABERTO': 3.5, 'MANDADO DE PRISAO EM ABERTO': 3.5,
                'VEICULO ROUBADO RECUPERADO': 2.5, 'VEICULO ROUBADO LOCALIZADO': 2.0,
                'ABANDONO DE MATERIAL': 1.5, 'NAO INFORMADA': 0.5,
            }
            df_t["peso_nat"] = df_t["natureza"].map(PESO_NATUREZA).fillna(0.5)
            df_t["score_intel"] = (
                df_t["qtd_armas"]*15 + np.log1p(df_t["qtd_drogas"].fillna(0))*4
                + df_t["qtd_drogas_itens"]*2 + df_t["qtd_veiculos_apreendidos"]*3
                + df_t["peso_nat"]
            ).astype("float32")
            df_t["data"] = pd.to_datetime(df_t["data"], errors="coerce")
            df_t["loc_clean"] = df_t["bairro"].apply(clean_name)
            logging.info(f"✅ Inteligência de Tropa carregada: {len(df_t)} registros.")
        except Exception as e:
            logging.error(f"❌ Erro ao carregar dados da tropa: {e}")

    # 1. Carregar Ocorrências
    clean_records = []
    if occurrence_source.endswith('.csv'):
        occ_raw = pd.read_csv(
            occurrence_source, dtype={'id': 'string', 'id_evento': 'string'}, low_memory=False,
        )
        original_count = len(occ_raw)
        occ_raw = deduplicate_mysql_rows(occ_raw)
        logging.info(f"Integridade MySQL: {original_count - len(occ_raw)} cópias equivalentes removidas da leitura.")
        logging.info("Normalizando %s ocorrências CSV (vetorizado)...", len(occ_raw))

        def source_column(name, default=None):
            if name in occ_raw:
                return occ_raw[name]
            return pd.Series(default, index=occ_raw.index)

        bairros = source_column('bairro')
        cidades = source_column('cidade')
        location_cache = {}

        def location_key(value):
            return '' if pd.isna(value) else str(value)

        def resolve_cached(bairro, cidade):
            key = (location_key(bairro), location_key(cidade))
            if key not in location_cache:
                location_cache[key] = resolve_occurrence_location(bairro, cidade)
                if normalize_text(cidade) == 'FORTALEZA':
                    # Keep tensor assignment consistent with the official
                    # alias-aware coverage audit.
                    canonical = canonicalize_fortaleza_bairro(bairro)
                    if canonical:
                        location_cache[key] = canonical
            return location_cache[key]

        tipos = source_column('tipo', '').astype(str).str.lower()
        flags_multi_event = multi_victim_event_flags(occ_raw)
        counts = pd.to_numeric(source_column('qtd_mortes', 1), errors='coerce')
        clean_records = pd.DataFrame({
            'data': pd.to_datetime(source_column('data'), errors='coerce'),
            'tipo': tipos,
            'bairro': bairros,
            'cidade': cidades,
            'loc_clean': [resolve_cached(bairro, cidade) for bairro, cidade in zip(bairros, cidades)],
            'tipo_evento': source_column('tipo_evento', '').astype(str).str.upper(),
            'arma': source_column('arma', '').astype(str).str.upper(),
            'latitude': source_column('latitude'),
            'longitude': source_column('longitude'),
            # CVLI sem total explícito continua representando uma vítima.
            'qtd_mortes': counts.where(counts.gt(0), np.where(tipos.eq('cvli'), 1.0, 0.0)),
            'multi_victim_event': flags_multi_event,
        }).to_dict('records')
        logging.info("Normalização concluída (%s combinações territoriais únicas).", len(location_cache))
    else:
        with open(occurrence_source, 'r', encoding='utf-8') as f:
            occ_raw = json.load(f)
        for item in occ_raw:
            if not isinstance(item, dict): continue
            d_dict = item.get('data', item) if isinstance(item.get('data'), dict) else item
            
            def extract_scalar(key):
                v = d_dict.get(key)
                if isinstance(v, list) and len(v) > 0: v = v[0]
                if isinstance(v, dict): v = v.get(key, next(iter(v.values())) if v else None)
                return v

            dt_val = extract_scalar('data')
            if dt_val is None: continue
            
            try:
                clean_records.append({
                    'id': extract_scalar('id'),
                    'id_evento': extract_scalar('id_evento'),
                    'hora': extract_scalar('hora'),
                    'data': pd.to_datetime(str(dt_val), errors='coerce'),
                    'tipo': str(extract_scalar('tipo') or '').lower(),
                    'bairro': extract_scalar('bairro'),
                    'cidade': extract_scalar('municipio') or extract_scalar('cidade'),
                    'loc_clean': resolve_occurrence_location(
                        extract_scalar('bairro_geo') or extract_scalar('bairro'),
                        extract_scalar('municipio') or extract_scalar('cidade')
                    ),
                    'tipo_evento': str(extract_scalar('tipo_evento') or '').upper(),
                    'arma': str(extract_scalar('arma') or '').upper(),
                    'latitude': extract_scalar('latitude'),
                    'longitude': extract_scalar('longitude'),
                    'qtd_mortes': sanitize_qtd_mortes(extract_scalar('qtd_mortes'), extract_scalar('tipo')),
                    'multi_victim_event': False
                })
            except: continue
    
    occ_df = deduplicate_mysql_rows(pd.DataFrame(clean_records)).dropna(subset=['data'])
    occ_df['cidade_clean'] = occ_df['cidade'].apply(normalize_text)
    
    # Geocodificação chama serviços externos ponto a ponto; ela não é necessária
    # para gerar os tensores a partir da base já consolidada.
    if update_geo_cache:
        update_geo_streets_cache(occ_df)
    else:
        logging.info("⏭️ Atualização do cache de ruas ignorada (use --update-geo-cache para executá-la).")

    # --- FILTRAGEM DE MORTES AO ACASO (ANOMALIAS NÃO-TÁTICAS) ---
    # Vetorizado: o apply por linha tornava o rebuild aparentemente travado em
    # bases grandes. A expressão preserva exatamente a regra anterior.
    filter_started = time.perf_counter()
    initial_cvli = len(occ_df[occ_df['tipo'] == 'cvli'])
    faction_by_location = {name: intel.get('faction', 'NEUTRO').upper() for name, intel in faccoes_dict.items()}
    factions = occ_df['loc_clean'].map(faction_by_location).fillna('NEUTRO')
    is_cvli = occ_df['tipo'].eq('cvli')
    is_firearm = occ_df['arma'].str.contains('FOGO', regex=False, na=False)
    is_multi = pd.to_numeric(occ_df['qtd_mortes'], errors='coerce').fillna(1).gt(1) | occ_df['multi_victim_event'].astype(bool)
    is_domestic = occ_df['tipo_evento'].str.contains(
        'FEMINICIDIO|PARENTE|BRIGA|VIZINHO|PASSIONAL|CULPOSO', regex=True, na=False,
    )
    is_cold_weapon = occ_df['arma'].str.contains(
        'BRANCA|FACA|PAULADA|ESPANCAMENTO|PEDRADA', regex=True, na=False,
    )
    occ_df['acaso'] = is_cvli & factions.eq('NEUTRO') & ~is_firearm & ~is_multi & (is_domestic | is_cold_weapon)
    acaso_by_region = occ_df.loc[occ_df['acaso']].groupby('cidade_clean').size().to_dict()
    logging.info(
        "Filtro tático avaliado para %s ocorrências em %.2fs.",
        len(occ_df), time.perf_counter() - filter_started,
    )
    
    # Apply the same tactical filter in every mesh mode so top-k vs
    # all-official experiments differ only in node coverage, not in targets.
    acaso_count = len(occ_df[occ_df['acaso'] == True])
    occ_df = occ_df[occ_df['acaso'] == False].copy()
    
    if acaso_count > 0:
        logging.info(f"🛡️ Filtro de Anomalias: {acaso_count} mortes ao acaso excluídas (Sinal tático preservado).")
    
    # 2. Calcular Estatísticas de CVLI para Seleção de Nós (BLINDAGEM TEMPORAL)
    # Para evitar "Selection Leakage", o ranking de importância dos bairros
    # deve ser baseado apenas em dados até o final de 2025.
    selection_cutoff = pd.Timestamp('2025-12-31')
    end_d = occ_df['data'].max()
    two_years_ago = selection_cutoff - pd.Timedelta(days=730)
    
    logging.info(f"🛡️ Seleção de nós baseada no período: {two_years_ago.date()} até {selection_cutoff.date()}")
    
    # Ranking para seleção de nós (usando apenas dados até o cutoff)
    cvli_ranking_recent = occ_df[
        (occ_df['tipo'] == 'cvli') & 
        (occ_df['data'] >= two_years_ago) &
        (occ_df['data'] <= selection_cutoff)
    ].groupby('loc_clean').size()
    fortaleza_cvli_ranking_recent = occ_df[
        (occ_df['tipo'] == 'cvli') &
        (occ_df['cidade_clean'] == 'FORTALEZA') &
        (occ_df['data'] >= two_years_ago) &
        (occ_df['data'] <= selection_cutoff)
    ].groupby('loc_clean').size()
    
    # Ranking histórico total apenas para metadados (não afeta seleção)
    cvli_counts_total = occ_df[occ_df['tipo'] == 'cvli'].groupby('loc_clean').size()
    fortaleza_cvli_counts_total = occ_df[
        (occ_df['tipo'] == 'cvli') & (occ_df['cidade_clean'] == 'FORTALEZA')
    ].groupby('loc_clean').size()

    # 3. Carregar e Filtrar Nós (Malha Dinâmica)
    with open(BAIRROS_FILE, 'r', encoding='utf-8') as f:
        nodes_raw = json.load(f)
    
    pre_records = []
    for name, info in nodes_raw.items():
        c_name = clean_name(name)
        if c_name == 'DIF': continue
        
        reg = info.get('regiao', 'interior').lower()
        city_meta = normalize_text(info.get('cidade_ibge', ''))
        
        # Sincronização de Regionalização: Prioridade RMF para municípios oficiais
        if city_meta in RMF_OFFICIAL: 
            reg = 'rmf'
        if c_name in RMF_OFFICIAL: 
            reg = 'rmf'
        
        # Usamos o ranking recente para a decisão de seleção, mas o total para metadados
        ranking_recent = fortaleza_cvli_ranking_recent if reg == 'fortaleza' else cvli_ranking_recent
        ranking_total = fortaleza_cvli_counts_total if reg == 'fortaleza' else cvli_counts_total
        recent_count = ranking_recent.get(c_name, 0)
        total_count = ranking_total.get(c_name, 0)
        
        # Inteligência de Facções
        intel = faccoes_dict.get(c_name, {})
        faction = intel.get('faction', info.get('faction', 'NEUTRO')).upper()
        tension_index = 0.5 if faction != 'NEUTRO' else 0.0
        if faction == 'DISPUTA': tension_index = 1.0
        if 'CAUCAIA' in c_name or 'MARACANAU' in c_name: tension_index = 1.0
        
        pre_records.append({
            'name': c_name, 'lat': info['lat'], 'long': info['long'],
            'regiao': reg, 'faction': faction, 'tension_index': tension_index,
            'recent_cvli': recent_count,
            'total_cvli': total_count
        })
    
    df_pool = pd.DataFrame(pre_records).drop_duplicates(subset=['name'])

    # A malha da capital não vem mais do cache legado de centros. Ela é
    # reconstruída integralmente a partir dos 121 bairros oficiais. Metadados
    # auxiliares são aproveitados somente quando o nome já foi reconciliado.
    official_fortaleza = load_official_fortaleza_bairros()
    legacy_fortaleza = df_pool[df_pool['regiao'] == 'fortaleza'].set_index('name')
    official_fortaleza['regiao'] = 'fortaleza'
    official_fortaleza['faction'] = official_fortaleza['name'].map(
        legacy_fortaleza['faction'] if not legacy_fortaleza.empty else pd.Series(dtype='object')
    ).fillna('NEUTRO')
    official_fortaleza['tension_index'] = official_fortaleza['faction'].map(
        lambda value: 1.0 if value == 'DISPUTA' else (0.5 if value != 'NEUTRO' else 0.0)
    )
    official_fortaleza['recent_cvli'] = official_fortaleza['name'].map(fortaleza_cvli_ranking_recent).fillna(0)
    official_fortaleza['total_cvli'] = official_fortaleza['name'].map(fortaleza_cvli_counts_total).fillna(0)
    official_fortaleza['structural_top40'] = (
        official_fortaleza['recent_cvli'].rank(method='first', ascending=False) <= 40
    )
    df_pool = pd.concat([
        df_pool[df_pool['regiao'] != 'fortaleza'],
        official_fortaleza.drop(columns=['official_name']),
    ], ignore_index=True)
    
    # Seleção Top-K por Região baseada no ranking de CVLI recente (2 anos)
    final_records = []
    
    # 1. Fortaleza: variantes experimentais, todas sobre a mesma malha oficial.
    f_pool = df_pool[df_pool['regiao'] == 'fortaleza'].sort_values('recent_cvli', ascending=False)
    official_names = set(official_fortaleza['name'])
    if fortaleza_node_mode == 'all_official':
        official_order = {name: index for index, name in enumerate(official_fortaleza['name'])}
        f_all = f_pool[f_pool['name'].isin(official_names)].copy()
        f_all['_official_order'] = f_all['name'].map(official_order)
        f_all = f_all.sort_values('_official_order').drop(columns='_official_order').reset_index(drop=True)
        if len(f_all) != mode_sizes[fortaleza_node_mode] or set(f_all['name']) != official_names:
            missing = sorted(official_names - set(f_all['name']))
            raise ValueError(
                'Tensor all_official exige cobertura exata dos 121 bairros; '
                f'encontrados={len(f_all)}, faltantes={missing[:10]}'
            )
    else:
        f_all = f_pool.head(mode_sizes[fortaleza_node_mode])
    final_records.extend(f_all.to_dict('records'))
    
    # 2. RMF: Top 40 municípios/bairros por CVLI recente (todas as cidades)
    rmf = df_pool[df_pool['regiao'] == 'rmf'].sort_values('recent_cvli', ascending=False).head(40)
    final_records.extend(rmf.to_dict('records'))
    
    # 3. Interior: Top 20 por CVLI recente
    i50 = df_pool[df_pool['regiao'] == 'interior'].sort_values('recent_cvli', ascending=False).head(20)
    final_records.extend(i50.to_dict('records'))
    
    nodes_df = pd.DataFrame(final_records).reset_index(drop=True)
    nodes_gdf = gpd.GeoDataFrame(nodes_df, geometry=gpd.points_from_xy(nodes_df.long, nodes_df.lat), crs="EPSG:4326")
    
    logging.info(
        f"📊 Malha Final: Fortaleza({len(f_all)}, modo={fortaleza_node_mode}), "
        f"RMF({len(rmf)}), Interior({len(i50)})"
    )

    # 4. Construir Tensores (Otimizado)
    # Janela Dinâmica: 01/01/2022 até a última data disponível (Maio/2026+)
    start_d = pd.Timestamp('2022-01-01')
    end_d = occ_df['data'].max()
    if pd.isna(end_d): end_d = pd.Timestamp.now().floor('D')
    
    date_range = pd.date_range(start_d, end_d)
    date_map = {d: i for i, d in enumerate(date_range)}

    fortaleza_cvli = occ_df[
        (occ_df['tipo'] == 'cvli') & (occ_df['cidade_clean'] == 'FORTALEZA')
    ]
    assigned = fortaleza_cvli['loc_clean'].isin(official_names)
    unmapped_cvli_records = int((~assigned).sum())
    unmapped_cvli_names = fortaleza_cvli.loc[~assigned, 'loc_clean'].value_counts().head(20).to_dict()
    if fortaleza_node_mode == 'all_official' and unmapped_cvli_records:
        raise ValueError(
            'Cobertura CVLI de Fortaleza incompleta: '
            f'{unmapped_cvli_records} registros não mapeados para os 121 bairros oficiais. '
            f'Principais nomes sem reconciliação: {unmapped_cvli_names}'
        )
    
    # Vetorização de booleanos
    occ_df['is_veiculo'] = occ_df['tipo_evento'].str.contains('ROUBO.*VEICULO|FURTO.*VEICULO|CARRO|MOTO', regex=True, na=False)
    occ_df['is_intel'] = occ_df['tipo_evento'].str.contains('LESAO.*BALA|DISPARO|TIRO|INVASAO', regex=True, na=False) | occ_df['arma'].str.contains('ARMA DE FOGO', regex=True, na=False)
    
    # Criar mapeamento de indices temporais para o dataframe
    occ_df['t_idx'] = occ_df['data'].map(date_map)
    occ_df = occ_df.dropna(subset=['t_idx'])
    occ_df['t_idx'] = occ_df['t_idx'].astype(int)

    tensor_metadata = {
        'fortaleza_node_mode': fortaleza_node_mode,
        'fortaleza_node_count': len(f_all),
        'fortaleza_coverage': 'all_official_121' if fortaleza_node_mode == 'all_official' else fortaleza_node_mode,
        'selection_cutoff': selection_cutoff.strftime('%Y-%m-%d'),
        'date_start': date_range[0].strftime('%Y-%m-%d'),
        'date_end': date_range[-1].strftime('%Y-%m-%d'),
        'fortaleza_cvli_records_unmapped': unmapped_cvli_records,
        'fortaleza_cvli_unmapped_names': unmapped_cvli_names,
        'fortaleza_cvli_tactical_filter_excluded': int(acaso_by_region.get('FORTALEZA', 0)),
    }

    for reg in ['fortaleza', 'rmf', 'interior']:
        reg_nodes = nodes_gdf[nodes_gdf['regiao'] == reg].copy().reset_index(drop=True)
        N = len(reg_nodes)
        if N == 0: continue
        
        logging.info(f"⏳ Processando tensores para {reg.upper()} ({N} nós)...")
        features = np.zeros((N, len(date_range), 37)) # Expandido para 37 (V37 Elite)
        node_map = {row['name']: i for i, row in reg_nodes.iterrows()}
        
        # Filtrar ocorrências da região ou que pertençam a cidades desta região (colapsando para a sede)
        if reg == 'fortaleza':
            # Evita que um municipio homonimo (ex.: Varjota) alimente um bairro da capital.
            reg_occ = occ_df[(occ_df['cidade_clean'] == 'FORTALEZA') & occ_df['loc_clean'].isin(node_map)].copy()
            if not reg_occ.empty:
                reg_occ['n_idx'] = reg_occ['loc_clean'].map(node_map)
        elif reg == 'rmf':
            # Na RMF, colapsamos todos os bairros para suas respectivas cidades-sede
            reg_occ = occ_df[occ_df['cidade'].str.upper().isin(node_map)].copy()
            reg_occ['n_idx'] = reg_occ['cidade'].str.upper().map(node_map)
        else:
            reg_occ = occ_df[occ_df['loc_clean'].isin(node_map)].copy()
            if not reg_occ.empty:
                reg_occ['n_idx'] = reg_occ['loc_clean'].map(node_map)
        
        # 3.1 Mapeamento de Tropa para Tensores (Canais 23 e 25)
        if not df_t.empty:
            df_t_reg = df_t[df_t['loc_clean'].isin(reg_nodes['name'])].copy()
            if not df_t_reg.empty:
                df_t_reg['n_idx'] = df_t_reg['loc_clean'].map({name: i for i, name in enumerate(reg_nodes['name'])})
                df_t_reg['t_idx'] = df_t_reg['data'].map({d: i for i, d in enumerate(date_range)})
                df_t_reg = df_t_reg.dropna(subset=['n_idx', 't_idx'])
                
                # Preenchimento Canal 25 (Intencionalidade)
                tropa_group = df_t_reg.groupby(['n_idx', 't_idx'])['score_intel'].sum()
                for (n, t), val in tropa_group.items():
                    features[int(n), int(t), 25] = val
                    # Canal 23 (Amenização fixa em 0.20 quando há ação)
                    features[int(n), int(t), 23] = 0.20

        # Preenchimento de ocorrências
        if not reg_occ.empty:
            # Canal 0: CVLI (Total de mortes, não apenas registros)
            cvli_rows = reg_occ[reg_occ['tipo'] == 'cvli']
            if not cvli_rows.empty:
                cvli_group = cvli_rows.groupby(['n_idx', 't_idx'])['qtd_mortes'].sum()
                for (n, t), val in cvli_group.items(): 
                    features[n, t, 0] = val
                    
                    # --- CHOQUE REAL POR ANOMALIA (Canal 25) ---
                    # Se houve mais de uma morte no mesmo dia/bairro, gera pulso de conflito
                    if val > 1:
                        # Adiciona sinal de ruptura proporcional (base 1.0 + 0.5 por vítima extra)
                        shock_val = 1.0 + (val - 1) * 0.5
                        features[n, t, 25] = max(features[n, t, 25], shock_val)
            
            veic_group = reg_occ[reg_occ['is_veiculo']].groupby(['n_idx', 't_idx']).size()
            for (n, t), val in veic_group.items(): features[n, t, 1] = val * 2.5
            
            intel_group = reg_occ[reg_occ['is_intel']].groupby(['n_idx', 't_idx']).size()
            for (n, t), val in intel_group.items(): features[n, t, 27] = val * 2.0
        
        # Preenchimento de Datas, Clima e Calendário
        from src.enrichment import is_brazil_holiday, is_cvp_hot_day, CACHE_FILE
        weather_cache = {}
        if os.path.exists(CACHE_FILE):
            with open(CACHE_FILE, 'r', encoding='utf-8') as f:
                raw_weather_cache = json.load(f)
            # Evita carregar/processar dados climáticos fora da janela válida.
            weather_cache = {
                str(key): value
                for key, value in raw_weather_cache.items()
                if CLIMATE_START_DATE <= pd.Timestamp(str(key)) <= CLIMATE_END_DATE
            }

        
        for d_idx, date in enumerate(date_range):
            # Dia da Semana (3-9)
            features[:, d_idx, 3 + date.weekday()] = 1.0
            if date.weekday() == 4: features[:, d_idx, 7] = 1.5 # Reforço Sexta
            
            # Meses (10-21)
            features[:, d_idx, 10 + date.month - 1] = 1.0
            
            # Fim de Semana (22)
            if date.weekday() >= 5: features[:, d_idx, 22] = 1.0
            
            # --- NOVOS CANAIS (V33) ---
            # 29: Feriado
            if is_brazil_holiday(date): features[:, d_idx, 29] = 1.0
            
            # 30: Dias Quentes CVP (01-10, 30, 31)
            if is_cvp_hot_day(date): features[:, d_idx, 30] = 1.0
            
            # 31 & 32: Clima Real (API Open-Meteo Cache), somente 2022-2026.
            if CLIMATE_START_DATE <= date <= CLIMATE_END_DATE:
                precip = weather_cache.get(date.strftime('%Y-%m-%d'), 0.0)
                precip = float(precip or 0.0)
                features[:, d_idx, 31] = precip
                if precip > 5.0: features[:, d_idx, 32] = 1.0 # Chuva significativa
            
        citywide_cvli_daily = None
        if reg == 'fortaleza':
            # Channel 28 is shared city-level context. Keep it independent of
            # the selected mesh size so common bairros receive identical
            # inputs in top-k and all-official experiments.
            city_cvli = occ_df[
                (occ_df['tipo'] == 'cvli') &
                (occ_df['cidade_clean'] == 'FORTALEZA') &
                occ_df['loc_clean'].isin(official_names)
            ].groupby('t_idx')['qtd_mortes'].sum()
            citywide_cvli_daily = np.zeros(len(date_range), dtype=np.float64)
            if not city_cvli.empty:
                citywide_cvli_daily[city_cvli.index.to_numpy(dtype=int)] = city_cvli.to_numpy(dtype=float)

        for n in range(N):
            features[n, :, 24] = pd.Series(features[n, :, 0]).rolling(window=7, min_periods=1).sum().values
            features[n, :, 2] = reg_nodes.iloc[n]['tension_index']
            features[n, :, 28] = (
                citywide_cvli_daily if reg == 'fortaleza'
                else features[:, :, 0].sum(axis=0)
            )

        # --- Matriz de Adjacência Tática (Substituindo adj_geo geográfica pura) ---
        frag_scores = np.zeros(N)
        if not df_t.empty and not df_t_reg.empty:
            frag_group = df_t_reg.groupby('n_idx')['score_intel'].sum()
            for n, val in frag_group.items():
                frag_scores[int(n)] = val
        
        max_frag = frag_scores.max() if frag_scores.max() > 0 else 1.0
        frag_norm = frag_scores / max_frag

        adj_geo = np.zeros((N, N)) # Salvamos como adj_geo para compatibilidade
        adj_conflict = np.eye(N)
        
        DIST_THRESHOLD_KM = 3.0
        RIVALRY_MULTIPLIER = 2.0
        
        lats = reg_nodes['lat'].values
        lons = reg_nodes['long'].values
        factions = reg_nodes['faction'].values
        
        for i in range(N):
            for j in range(N):
                if i != j:
                    dist = haversine(lons[i], lats[i], lons[j], lats[j])
                    
                    # Matriz Tática (adj_geo)
                    if dist <= DIST_THRESHOLD_KM:
                        weight = 1.0 / (dist + 0.1)
                        is_enemy = (factions[i] != factions[j]) and (factions[i] != 'NEUTRO') and (factions[j] != 'NEUTRO')
                        if is_enemy:
                            weight *= RIVALRY_MULTIPLIER
                            frag_j = frag_norm[j]
                            if frag_j > 0.1:
                                weight *= (1.0 + frag_j) # Ataque direcionado à ferida
                        adj_geo[i, j] = weight
                    
                    # Matriz de Conflito Histórico (adj_conflict)
                    if dist < 6.0 and factions[i] != 'NEUTRO' and factions[j] != 'NEUTRO' and factions[i] != factions[j]:
                        adj_conflict[i, j] = 1.0
        
        os.makedirs(processed_dir, exist_ok=True)
        with open(os.path.join(processed_dir, f'processed_{reg}.pkl'), 'wb') as f:
            regional_metadata = dict(tensor_metadata)
            regional_metadata['region'] = reg
            regional_metadata['node_count'] = N
            pickle.dump({
                'node_features': features,
                'adj_geo': adj_geo,
                'adj_conflict': adj_conflict,
                'nodes_gdf': reg_nodes,
                'dates': date_range,
                'metadata': regional_metadata,
            }, f)
        logging.info(f"✅ {reg.upper()} Concluído (V33 Features).")

# Canonical research entrypoint. ISM remains available for historical reproduction.
from src.core.stgat_data_processing import process_stgat_data

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description="Build the validated 121-node ST-GAT research tensor.")
    parser.add_argument("--sync-mysql",action="store_true")
    parser.add_argument("--legacy-ism",action="store_true")
    parser.add_argument("--fortaleza-node-mode",choices=["top40","top60","top40_plus20_recent","all_official"],default=None)
    parser.add_argument("--processed-dir",default=None)
    parser.add_argument("--occurrences-file",default=None)
    parser.add_argument("--observed-through",default=None)
    parser.add_argument("--update-geo-cache",action="store_true")
    args=parser.parse_args()
    if args.legacy_ism or args.fortaleza_node_mode is not None:
        process_ism_data(sync_mysql=args.sync_mysql,update_geo_cache=args.update_geo_cache,
            fortaleza_node_mode=args.fortaleza_node_mode or "top40",processed_dir=args.processed_dir,
            occurrences_file=args.occurrences_file)
    else:
        if args.update_geo_cache:
            parser.error("Geocoding is not part of the validated ST-GAT contract.")
        if args.sync_mysql:
            import subprocess
            if check_and_download_mysql_data():
                subprocess.run([sys.executable,"scripts/merge_new_data.py","data/raw/dados_status.json"],check=True)
                # The merge command itself invokes this default builder.
                sys.exit(0)
        report=process_stgat_data(args.occurrences_file,args.processed_dir,args.observed_through)
        if report['active_snapshot_updated']:
            import subprocess
            subprocess.run([sys.executable,"research/benchmarks/research_daily_maintenance_20261206.py"],check=True)
