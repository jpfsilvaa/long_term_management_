from __future__ import annotations

import re
from pathlib import Path
import pandas as pd
import unicodedata


SPECIALTIES_TO_REMOVE = ["anestesia dor", "ort esp", "oftalmo urg", "eef", "eef local"]
THEATRES_TO_REMOVE = ["cca_urg"]

# Arquivos-alvo (sem extensão)
FILE_ESPECIALIDADES = "especialidades"
FILE_DISP_TIMES = "disp_times(lambda)"
FILE_DISP_TIMES_MORE_AV = "disp_times(lambda)_"
FILE_INFRA_SALAS = "infra_salas(psi)"
FILE_PERMISSAO_SALA = "permissao_sala(alpha)"
FILE_PERMISSAO_SALA_MORE_AV = "permissao_sala(alpha)_"
FILE_DISP_ANESTESISTA = "disp_anestesista(A)"


def remove_accents(text: str) -> str:
    """Remove acentos de uma string preservando caracteres básicos."""
    normalized = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def _normalize_value(x):
    if not isinstance(x, str):
        return x

    x = x.lower()
    x = remove_accents(x)
    x = x.replace("/", " ")
    if 'tumor' in x:
        x = x.replace("tumor", "tu")
    
    return x


def normalize_df_strings(file_path: Path) -> pd.DataFrame:
    """Lê CSV e normaliza textos."""
    df = pd.read_csv(file_path)

    df.columns = [c.lower() for c in df.columns]
    df.columns = [c.replace("tumor", "tu") if "tumor" in c else c for c in df.columns]  
    df.columns = [
        c if c == "sub-especialidade/sala" else remove_accents(c).replace("/", " ")
        for c in df.columns
    ]

    df = df.map(_normalize_value)

    return df


def _contains_any_pattern(terms: list[str]) -> re.Pattern:
    """Cria um regex seguro para 'contains' (OR) com escape."""
    return re.compile("|".join(map(re.escape, terms)))


def _filter_out_rows(df: pd.DataFrame, column: str, terms: list[str]) -> pd.DataFrame:
    """Remove linhas em que df[column] contém qualquer termo."""    
    pattern = _contains_any_pattern(terms)
    # na=False evita erro em NaN e mantém comportamento estável
    return df[~df[column].str.contains(pattern, na=False)]


def _drop_cols_containing(df: pd.DataFrame, terms: list[str]) -> pd.DataFrame:
    """Remove colunas cujo nome contenha qualquer termo."""
    pattern = _contains_any_pattern(terms)
    cols_to_drop = [c for c in df.columns if pattern.search(c)]
    return df.drop(columns=cols_to_drop) if cols_to_drop else df


def _drop_cols_containing_any(df: pd.DataFrame, *terms_groups: list[str]) -> pd.DataFrame:
    """Remove colunas cujo nome contenha qualquer termo de qualquer grupo."""
    merged = [t for group in terms_groups for t in group]
    return _drop_cols_containing(df, merged)


def clean_instance(files_path: Path) -> None:
    """Aplica tratamentos por arquivo e sobrescreve os CSVs processados."""
    handlers = {
        FILE_ESPECIALIDADES: _handle_especialidades,
        FILE_DISP_TIMES: _handle_disp_times,
        FILE_DISP_TIMES_MORE_AV: _handle_disp_times,
        FILE_INFRA_SALAS: _handle_infra_salas,
        FILE_PERMISSAO_SALA: _handle_permissao_sala,
        FILE_PERMISSAO_SALA_MORE_AV: _handle_permissao_sala,
        FILE_DISP_ANESTESISTA: _handle_noop_only_normalize,
    }

    for csv_path in sorted(files_path.glob("*.csv")):
        stem = csv_path.stem
        handler = handlers.get(stem)
        if not handler:
            continue

        print(csv_path.name)
        df = normalize_df_strings(csv_path)
        df = handler(df)
        df.to_csv(csv_path, index=False)


def _handle_especialidades(df: pd.DataFrame) -> pd.DataFrame:
    if "gast ob" in df["sub-especialidades"].values:
        df = df[df["sub-especialidades"] != "gast ob"]
        df.loc[df["sub-especialidades"] == "gast vb", "sub-especialidades"] = "gast vb ob"
    
    return _filter_out_rows(df, "sub-especialidades", SPECIALTIES_TO_REMOVE)


def _handle_disp_times(df: pd.DataFrame) -> pd.DataFrame:
    if "gast ob" in df.columns:
        df["gast vb ob"] = df["gast vb"] + df["gast ob"]
        df = df.drop(columns=["gast vb", "gast ob"])
    
    return _drop_cols_containing(df, SPECIALTIES_TO_REMOVE)


def _handle_infra_salas(df: pd.DataFrame) -> pd.DataFrame:
    if "gast vb" in df['sub-especialidade/sala'].values:
        df = df[df["sub-especialidade/sala"] != "gast ob"]
        df.loc[df['sub-especialidade/sala'] == "gast vb", 'sub-especialidade/sala'] = "gast vb ob"
    
    df = _filter_out_rows(df, "sub-especialidade/sala", SPECIALTIES_TO_REMOVE)
    df = _drop_cols_containing(df, THEATRES_TO_REMOVE)
    return df


def _handle_permissao_sala(df: pd.DataFrame) -> pd.DataFrame:
    if "gast ob_7" in df.columns:
        df["gast ob_7"] = df["gast vb_7"]
        df.columns = [c.replace("gast ob", "gast vb ob") if "gast ob" in c else c for c in df.columns]
        SPECIALTIES_TO_REMOVE.append("gast vb_")
    
    return _drop_cols_containing_any(df, THEATRES_TO_REMOVE, SPECIALTIES_TO_REMOVE)


def _handle_noop_only_normalize(df: pd.DataFrame) -> pd.DataFrame:
    return df


def main() -> None:
    curr_dir = Path(__file__).resolve().parent.parent
    instance_path = curr_dir / "instances" / "INST_SEP26"
    print(curr_dir)
    clean_instance(instance_path)


if __name__ == "__main__":
    main()