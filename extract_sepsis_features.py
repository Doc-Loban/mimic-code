"""
Скрипт для экстракции всех возможных признаков из MIMIC-IV v3.1 для прогнозирования сепсиса.

Этот скрипт извлекает широкий спектр признаков, которые могут иметь значение для 
прогнозирования сепсиса, включая:
- Демографические данные
- Жизненные показатели (vitals)
- Лабораторные тесты
- Оценки тяжести состояния (SOFA, SIRS, LODS, SAPS II, OASIS, APS III)
- Коморбидности (индекс Charlson)
- Медикаменты (антибиотики, вазопрессоры)
- Органная недостаточность (KDIGO, MELD)
- Признаки инфекции (Sepsis-3)
- Вентиляция и другие вмешательства
"""

import duckdb
import pandas as pd
from pathlib import Path
from datetime import datetime


def connect_to_database(db_path: str) -> duckdb.DuckDBPyConnection:
    """Подключение к базе данных MIMIC-IV."""
    if not Path(db_path).exists():
        raise FileNotFoundError(f"База данных не найдена: {db_path}")
    
    con = duckdb.connect(db_path)
    
    # Подключаем схемы MIMIC-IV
    con.execute("""
        ATTACH IF NOT EXISTS ':memory:' AS mimiciv_hosp;
        ATTACH IF NOT EXISTS ':memory:' AS mimiciv_icu;
        ATTACH IF NOT EXISTS ':memory:' AS mimiciv_derived;
    """)
    
    return con


def extract_demographics(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Извлечение демографических признаков.
    
    Включает:
    - Возраст на момент поступления
    - Пол
    - Расу/этническую принадлежность
    - Вес и рост
    """
    query = """
    SELECT
        ie.subject_id,
        ie.hadm_id,
        ie.stay_id,
        pat.gender AS sex,
        pat.race AS ethnicity,
        EXTRACT(EPOCH FROM (ie.intime - pat.dob))/36524.25 AS age_years,
        wd.weight_first AS weight_first_kg,
        wd.weight_last AS weight_last_kg,
        h.height AS height_cm,
        ie.intime AS icu_intime,
        ie.outtime AS icu_outtime,
        adm.admittime AS hospital_admittime,
        adm.dischtime AS hospital_dischtime,
        adm.deathtime AS hospital_deathtime,
        adm.admission_type,
        adm.admission_location,
        adm.discharge_location,
        CASE WHEN adm.deathtime IS NOT NULL THEN 1 ELSE 0 END AS hospital_mortality
    FROM mimiciv_icu.icustays ie
    LEFT JOIN mimiciv_hosp.patients pat ON ie.subject_id = pat.subject_id
    LEFT JOIN mimiciv_hosp.admissions adm ON ie.hadm_id = adm.hadm_id
    LEFT JOIN mimiciv_derived.weight_durations wd ON ie.stay_id = wd.stay_id
    LEFT JOIN mimiciv_derived.height h ON ie.subject_id = h.subject_id
    ORDER BY ie.stay_id
    """
    return con.execute(query).fetchdf()


def extract_vitalsigns_firstday(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Извлечение жизненных показателей за первые 24 часа.
    
    Включает:
    - Частота сердечных сокращений (min, max, mean)
    - Артериальное давление (SBP, DBP, MBP - min, max, mean)
    - Частота дыхания (min, max, mean)
    - Температура тела (min, max, mean)
    - SpO2 (min, max, mean)
    - Глюкоза (min, max, mean)
    """
    query = """
    SELECT * FROM mimiciv_derived.first_day_vitalsign
    ORDER BY stay_id
    """
    return con.execute(query).fetchdf()


def extract_laboratory_tests_firstday(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Извлечение лабораторных тестов за первые 24 часа.
    
    Включает:
    - Полный анализ крови (CBC): гематокрит, гемоглобин, тромбоциты, лейкоциты
    - Биохимия: альбумин, глобулин, общий белок, анионный разрыв, бикарбонат,
      BUN, кальций, хлорид, креатинин, глюкоза, натрий, калий
    - Дифференциал крови: базофилы, эозинофилы, лимфоциты, моноциты, нейтрофилы,
      атипичные лимфоциты, палочкоядерные, незрелые гранулоциты, метамиелоциты, NRBC
    - Коагуляция: D-димер, фибриноген, тромбин, INR, PT, PTT
    - Ферменты печени: ALT, ALP, AST, амилаза, билирубин (общий, прямой, непрямой),
      CK/CPK, CK-MB, GGT, LD/LDH
    """
    query = """
    SELECT * FROM mimiciv_derived.first_day_lab
    ORDER BY stay_id
    """
    return con.execute(query).fetchdf()


def extract_blood_gas_firstday(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Извлечение показателей газового состава крови за первые 24 часа.
    
    Включает:
    - pH, pCO2, pO2
    - Бикарбонат, базовый избыток
    - Лактат
    - FiO2, SpO2
    - P/F ratio (PaO2/FiO2)
    """
    query = """
    SELECT * FROM mimiciv_derived.first_day_bg
    ORDER BY stay_id
    """
    return con.execute(query).fetchdf()


def extract_gcs_firstday(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Извлечение шкалы комы Глазго (GCS) за первые 24 часа.
    """
    query = """
    SELECT * FROM mimiciv_derived.first_day_gcs
    ORDER BY stay_id
    """
    return con.execute(query).fetchdf()


def extract_sofa_score(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Извлечение SOFA score (Sequential Organ Failure Assessment).
    
    Ключевой показатель для диагностики сепсиса по критериям Sepsis-3.
    Включает компоненты:
    - Респираторная система (PaO2/FiO2)
    - Коагуляция (тромбоциты)
    - Печень (билирубин)
    - Сердечно-сосудистая система (вазопрессоры, MAP)
    - ЦНС (GCS)
    - Почечная функция (креатинин, диурез)
    """
    query = """
    SELECT 
        stay_id,
        starttime,
        endtime,
        respiration_24hours,
        coagulation_24hours,
        liver_24hours,
        cardiovascular_24hours,
        cns_24hours,
        renal_24hours,
        sofa_24hours AS sofa_score
    FROM mimiciv_derived.sofa
    ORDER BY stay_id, starttime
    """
    return con.execute(query).fetchdf()


def extract_sirs_score(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Извлечение SIRS score (Systemic Inflammatory Response Syndrome).
    
    Исторический критерий для выявления сепсиса.
    Включает:
    - Температура (<36°C или >38°C)
    - ЧСС (>90 уд/мин)
    - ЧДД (>20/мин или PaCO2 <32 мм рт.ст.)
    - Лейкоциты (<4 или >12 тыс/мкл, или >10% палочкоядерных)
    """
    query = """
    SELECT * FROM mimiciv_derived.sirs
    ORDER BY stay_id
    """
    return con.execute(query).fetchdf()


def extract_sepsis3_labels(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Извлечение целевой переменной - сепсис по критериям Sepsis-3.
    
    Sepsis-3 определяется как:
    - Подозрение на инфекцию (антибиотики + посевы)
    - Увеличение SOFA score >= 2
    
    Также включает временные метки для построения временных рядов.
    """
    query = """
    SELECT 
        subject_id,
        stay_id,
        antibiotic_time,
        culture_time,
        suspected_infection_time,
        sofa_time,
        sofa_score,
        respiration,
        coagulation,
        liver,
        cardiovascular,
        cns,
        renal,
        sepsis3 AS has_sepsis
    FROM mimiciv_derived.sepsis3
    ORDER BY stay_id
    """
    return con.execute(query).fetchdf()


def extract_suspicion_of_infection(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Извлечение данных о подозрении на инфекцию.
    
    Включает информацию о:
    - Антибиотикотерапии
    - Посевах (культурах)
    - Типах образцов
    - Положительных результатах
    """
    query = """
    SELECT * FROM mimiciv_derived.suspicion_of_infection
    ORDER BY stay_id
    """
    return con.execute(query).fetchdf()


def extract_comorbidities(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Извлечение коморбидностей по индексу Charlson.
    
    Включает:
    - Инфаркт миокарда
    - Застойная сердечная недостаточность
    - Заболевание периферических сосудов
    - Цереброваскулярное заболевание
    - Деменция
    - Хроническое легочное заболевание
    - Ревматологическое заболевание
    - Язвенная болезнь
    - Заболевания печени
    - Диабет
    - Гемиплегия
    - Заболевания почек
    - Опухоли
    - ВИЧ/СПИД
    - Общий индекс Charlson
    """
    query = """
    SELECT * FROM mimiciv_derived.charlson
    ORDER BY hadm_id
    """
    return con.execute(query).fetchdf()


def extract_other_scores(con: duckdb.DuckDBPyConnection) -> dict:
    """
    Извлечение других прогностических шкал.
    
    Включает:
    - LODS (Logistic Organ Dysfunction System)
    - SAPS II (Simplified Acute Physiology Score)
    - OASIS (Oxford Acute Severity of Illness Score)
    - APS III (Acute Physiology Score III)
    """
    scores = {}
    
    # LODS
    query = """SELECT * FROM mimiciv_derived.lods ORDER BY stay_id"""
    scores['lods'] = con.execute(query).fetchdf()
    
    # SAPS II
    query = """SELECT subject_id, hadm_id, stay_id, sapsii, sapsii_prob 
               FROM mimiciv_derived.sapsii ORDER BY stay_id"""
    scores['sapsii'] = con.execute(query).fetchdf()
    
    # OASIS
    query = """SELECT subject_id, hadm_id, stay_id, oasis, oasis_prob 
               FROM mimiciv_derived.oasis ORDER BY stay_id"""
    scores['oasis'] = con.execute(query).fetchdf()
    
    # APS III
    query = """SELECT subject_id, hadm_id, stay_id, apsiii, apsiii_prob 
               FROM mimiciv_derived.apsiii ORDER BY stay_id"""
    scores['apsiii'] = con.execute(query).fetchdf()
    
    return scores


def extract_antibiotics(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Извлечение информации об антибиотикотерапии.
    
    Важный признак для выявления подозрения на инфекцию.
    """
    query = """
    SELECT 
        subject_id,
        hadm_id,
        stay_id,
        antibiotic,
        starttime,
        stoptime,
        duration_hours
    FROM mimiciv_derived.antibiotic
    ORDER BY stay_id, starttime
    """
    return con.execute(query).fetchdf()


def extract_vasoactive_agents(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Извлечение информации о вазоактивных препаратах.
    
    Важно для оценки сердечно-сосудистой недостаточности при сепсисе.
    Включает:
    - Норадреналин
    - Адреналин
    - Допамин
    - Добутамин
    - Фенилэфрин
    - Вазопрессин
    - Милридон
    """
    query = """
    SELECT 
        subject_id,
        stay_id,
        starttime,
        endtime,
        rate_epinephrine,
        rate_norepinephrine,
        rate_dopamine,
        rate_dobutamine,
        rate_phenylephrine,
        rate_vasopressin,
        rate_milrinone
    FROM mimiciv_derived.vasoactive_agent
    ORDER BY stay_id, starttime
    """
    return con.execute(query).fetchdf()


def extract_ventilation(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Извлечение информации о механической вентиляции.
    
    Важно для оценки респираторной функции.
    """
    query = """
    SELECT 
        subject_id,
        stay_id,
        starttime,
        endtime,
        ventilation_status,
        device
    FROM mimiciv_derived.ventilation
    ORDER BY stay_id, starttime
    """
    return con.execute(query).fetchdf()


def extract_rrt(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Извлечение информации о заместительной почечной терапии (RRT).
    
    Важно для оценки почечной недостаточности.
    """
    query = """
    SELECT 
        subject_id,
        stay_id,
        starttime,
        endtime,
        rrt_type
    FROM mimiciv_derived.rrt
    ORDER BY stay_id, starttime
    """
    return con.execute(query).fetchdf()


def extract_kdigo_stages(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Извлечение стадий ОПП по классификации KDIGO.
    
    KDIGO (Kidney Disease: Improving Global Outcomes) - 
    классификация острого повреждения почек.
    """
    query = """
    SELECT * FROM mimiciv_derived.kdigo_stages
    ORDER BY stay_id, charttime
    """
    return con.execute(query).fetchdf()


def extract_invasive_lines(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Извлечение информации об инвазивных линиях.
    
    Может быть фактором риска инфекции.
    """
    query = """
    SELECT 
        subject_id,
        stay_id,
        line_type,
        inserttime,
        removetime,
        location
    FROM mimiciv_derived.invasive_line
    ORDER BY stay_id, inserttime
    """
    return con.execute(query).fetchdf()


def extract_microbiology(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Извлечение микробиологических данных.
    
    Критически важно для подтверждения инфекции.
    """
    query = """
    SELECT 
        micro_specimen_id,
        subject_id,
        hadm_id,
        chartdate,
        charttime,
        spec_type_desc AS specimen_type,
        org_name AS organism,
        ab_name AS antibiotic_tested,
        interpretation,
        dilution_text
    FROM mimiciv_hosp.microbiologyevents
    WHERE subject_id IN (SELECT DISTINCT subject_id FROM mimiciv_icu.icustays)
    ORDER BY subject_id, charttime
    """
    return con.execute(query).fetchdf()


def extract_inflammation_markers(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Извлечение маркеров воспаления.
    
    Включает C-реактивный белок (CRP) и другие.
    """
    query = """
    SELECT * FROM mimiciv_derived.inflammation
    ORDER BY subject_id, charttime
    """
    return con.execute(query).fetchdf()


def create_master_dataset(con: duckdb.DuckDBPyConnection, output_path: str = None):
    """
    Создание мастер-датасета со всеми признаками для прогнозирования сепсиса.
    
    Объединяет все источники данных в единую таблицу.
    """
    print("Извлечение демографических данных...")
    demographics = extract_demographics(con)
    
    print("Извлечение жизненных показателей (первые 24 часа)...")
    vitals = extract_vitalsigns_firstday(con)
    
    print("Извлечение лабораторных тестов (первые 24 часа)...")
    labs = extract_laboratory_tests_firstday(con)
    
    print("Извлечение газов крови (первые 24 часа)...")
    bg = extract_blood_gas_firstday(con)
    
    print("Извлечение GCS (первые 24 часа)...")
    gcs = extract_gcs_firstday(con)
    
    print("Извлечение SOFA score...")
    sofa = extract_sofa_score(con)
    
    print("Извлечение SIRS score...")
    sirs = extract_sirs_score(con)
    
    print("Извлечение Sepsis-3 labels...")
    sepsis3 = extract_sepsis3_labels(con)
    
    print("Извлечение коморбидностей...")
    comorbidities = extract_comorbidities(con)
    
    print("Извлечение дополнительных шкал...")
    other_scores = extract_other_scores(con)
    
    # Создаем базовый датасет на уровне ICU stay
    print("\nОбъединение данных...")
    
    # Начинаем с демографии
    master = demographics.copy()
    
    # Добавляем виталы
    master = master.merge(vitals, on=['subject_id', 'stay_id'], how='left')
    
    # Добавляем лабораторию
    master = master.merge(labs, on=['subject_id', 'stay_id'], how='left')
    
    # Добавляем газы крови
    master = master.merge(bg, on=['subject_id', 'stay_id'], how='left')
    
    # Добавляем GCS
    master = master.merge(gcs, on=['subject_id', 'stay_id'], how='left')
    
    # Добавляем SIRS (на уровне admission)
    master = master.merge(sirs[['subject_id', 'hadm_id', 'stay_id', 'sirs']], 
                          on=['subject_id', 'hadm_id', 'stay_id'], how='left')
    
    # Добавляем максимальный SOFA score за время пребывания
    sofa_max = sofa.groupby('stay_id').agg({
        'sofa_score': 'max',
        'respiration_24hours': 'max',
        'coagulation_24hours': 'max',
        'liver_24hours': 'max',
        'cardiovascular_24hours': 'max',
        'cns_24hours': 'max',
        'renal_24hours': 'max'
    }).reset_index()
    sofa_max.columns = ['stay_id'] + [f'sofa_{col}_max' for col in sofa_max.columns[1:]]
    master = master.merge(sofa_max, on='stay_id', how='left')
    
    # Добавляем коморбидности
    master = master.merge(comorbidities, on=['subject_id', 'hadm_id'], how='left')
    
    # Добавляем другие шкалы
    for score_name, score_df in other_scores.items():
        master = master.merge(score_df, on=['subject_id', 'hadm_id', 'stay_id'], how='left')
    
    # Добавляем целевую переменную (sepsis3)
    sepsis_agg = sepsis3.groupby('stay_id').agg({
        'has_sepsis': 'max',
        'sofa_score': 'max',
        'antibiotic_time': 'min',
        'culture_time': 'min',
        'suspected_infection_time': 'min'
    }).reset_index()
    sepsis_agg.columns = ['stay_id', 'target_sepsis3'] + list(sepsis_agg.columns[2:])
    master = master.merge(sepsis_agg, on='stay_id', how='left')
    master['target_sepsis3'] = master['target_sepsis3'].fillna(0).astype(int)
    
    # Сохраняем результат
    if output_path:
        print(f"\nСохранение мастер-датасета в {output_path}...")
        master.to_csv(output_path, index=False)
        print(f"Размер датасета: {master.shape}")
        print(f"Количество признаков: {len(master.columns)}")
    
    return master


def extract_all_features_to_parquet(db_path: str, output_dir: str):
    """
    Извлечение всех признаков в отдельные parquet файлы.
    
    Args:
        db_path: Путь к базе данных DuckDB
        output_dir: Директория для сохранения результатов
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Подключение к базе данных: {db_path}")
    con = connect_to_database(db_path)
    
    try:
        # Извлекаем каждый набор признаков в отдельный файл
        datasets = {
            '01_demographics.csv': lambda: extract_demographics(con),
            '02_vitalsigns_firstday.csv': lambda: extract_vitalsigns_firstday(con),
            '03_laboratory_firstday.csv': lambda: extract_laboratory_tests_firstday(con),
            '04_blood_gas_firstday.csv': lambda: extract_blood_gas_firstday(con),
            '05_gcs_firstday.csv': lambda: extract_gcs_firstday(con),
            '06_sofa_score.csv': lambda: extract_sofa_score(con),
            '07_sirs_score.csv': lambda: extract_sirs_score(con),
            '08_sepsis3_labels.csv': lambda: extract_sepsis3_labels(con),
            '09_suspicion_of_infection.csv': lambda: extract_suspicion_of_infection(con),
            '10_comorbidities_charlson.csv': lambda: extract_comorbidities(con),
            '11_antibiotics.csv': lambda: extract_antibiotics(con),
            '12_vasoactive_agents.csv': lambda: extract_vasoactive_agents(con),
            '13_ventilation.csv': lambda: extract_ventilation(con),
            '14_rrt.csv': lambda: extract_rrt(con),
            '15_kdigo_stages.csv': lambda: extract_kdigo_stages(con),
            '16_invasive_lines.csv': lambda: extract_invasive_lines(con),
            '17_inflammation_markers.csv': lambda: extract_inflammation_markers(con),
        }
        
        for filename, extractor in datasets.items():
            print(f"Извлечение: {filename}")
            try:
                df = extractor()
                output_path = output_dir / filename
                df.to_csv(output_path, index=False)
                print(f"  -> Сохранено: {output_path} ({df.shape[0]} строк, {df.shape[1]} столбцов)")
            except Exception as e:
                print(f"  -> Ошибка: {e}")
        
        # Создаем мастер-датасет
        print("\nСоздание мастер-датасета...")
        master = create_master_dataset(con, output_dir / 'master_sepsis_dataset.csv')
        
        # Создаем словарь признаков
        feature_dict = {
            'demographic': [
                'age_years', 'sex', 'ethnicity', 'weight_first_kg', 'weight_last_kg', 
                'height_cm', 'admission_type', 'admission_location'
            ],
            'vitalsigns': [
                'heart_rate_min', 'heart_rate_max', 'heart_rate_mean',
                'sbp_min', 'sbp_max', 'sbp_mean',
                'dbp_min', 'dbp_max', 'dbp_mean',
                'mbp_min', 'mbp_max', 'mbp_mean',
                'resp_rate_min', 'resp_rate_max', 'resp_rate_mean',
                'temperature_min', 'temperature_max', 'temperature_mean',
                'spo2_min', 'spo2_max', 'spo2_mean',
                'glucose_min', 'glucose_max', 'glucose_mean'
            ],
            'laboratory_cbc': [
                'hematocrit_min', 'hematocrit_max',
                'hemoglobin_min', 'hemoglobin_max',
                'platelets_min', 'platelets_max',
                'wbc_min', 'wbc_max'
            ],
            'laboratory_chemistry': [
                'albumin_min', 'albumin_max',
                'aniongap_min', 'aniongap_max',
                'bicarbonate_min', 'bicarbonate_max',
                'bun_min', 'bun_max',
                'calcium_min', 'calcium_max',
                'chloride_min', 'chloride_max',
                'creatinine_min', 'creatinine_max',
                'glucose_min', 'glucose_max',
                'sodium_min', 'sodium_max',
                'potassium_min', 'potassium_max'
            ],
            'laboratory_coagulation': [
                'd_dimer_min', 'd_dimer_max',
                'fibrinogen_min', 'fibrinogen_max',
                'inr_min', 'inr_max',
                'pt_min', 'pt_max',
                'ptt_min', 'ptt_max'
            ],
            'laboratory_enzymes': [
                'alt_min', 'alt_max',
                'alp_min', 'alp_max',
                'ast_min', 'ast_max',
                'bilirubin_total_min', 'bilirubin_total_max',
                'bilirubin_direct_min', 'bilirubin_direct_max',
                'ld_ldh_min', 'ld_ldh_max'
            ],
            'blood_gas': [
                'ph_min', 'ph_max',
                'pco2_min', 'pco2_max',
                'po2_min', 'po2_max',
                'pao2fio2ratio_min', 'pao2fio2ratio_max',
                'lactate_min', 'lactate_max',
                'bicarbonate_min', 'bicarbonate_max'
            ],
            'neurological': [
                'gcs_min', 'gcs_motor_min', 'gcs_verbal_min', 'gcs_eyes_min'
            ],
            'severity_scores': [
                'sofa_score_max', 'sirs', 'lods', 'sapsii', 'oasis', 'apsiii'
            ],
            'organ_failure_sofa': [
                'sofa_respiration_24hours_max',
                'sofa_coagulation_24hours_max',
                'sofa_liver_24hours_max',
                'sofa_cardiovascular_24hours_max',
                'sofa_cns_24hours_max',
                'sofa_renal_24hours_max'
            ],
            'comorbidities': [
                'myocardial_infarct', 'congestive_heart_failure',
                'peripheral_vascular_disease', 'cerebrovascular_disease',
                'dementia', 'chronic_pulmonary_disease',
                'rheumatic_disease', 'peptic_ulcer_disease',
                'mild_liver_disease', 'diabetes_uncomplicated',
                'hemiplegia', 'moderate_severe_renal_disease',
                'solid_tumor', 'leukemia', 'lymphoma',
                'moderate_severe_liver_disease', 'aids',
                'charlson_comorbidity_index'
            ],
            'target': ['target_sepsis3']
        }
        
        # Сохраняем словарь признаков
        import json
        with open(output_dir / 'feature_dictionary.json', 'w', encoding='utf-8') as f:
            json.dump(feature_dict, f, indent=2, ensure_ascii=False)
        
        print(f"\nСловарь признаков сохранен: {output_dir / 'feature_dictionary.json'}")
        
    finally:
        con.close()
    
    print("\n" + "="*60)
    print("ЭКСТРАКЦИЯ ЗАВЕРШЕНА")
    print("="*60)
    print(f"Все файлы сохранены в директории: {output_dir}")
    print("\nОсновные файлы:")
    print("  - master_sepsis_dataset.csv: объединенный датасет для ML")
    print("  - feature_dictionary.json: описание групп признаков")
    print("  - 01-17_*.csv: отдельные наборы признаков")


if __name__ == "__main__":
    # Путь к базе данных MIMIC-IV
    DB_PATH = "mimic-iv/mimic4.db"
    OUTPUT_DIR = "sepsis_features_output"
    
    print("="*60)
    print("ЭКСТРАКЦИЯ ПРИЗНАКОВ MIMIC-IV ДЛЯ ПРОГНОЗИРОВАНИЯ СЕПСИСА")
    print("="*60)
    print(f"База данных: {DB_PATH}")
    print(f"Выходная директория: {OUTPUT_DIR}")
    print("="*60)
    
    # Запуск экстракции
    extract_all_features_to_parquet(DB_PATH, OUTPUT_DIR)
