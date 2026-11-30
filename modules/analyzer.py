"""AST + scikit-learn (TF-IDF / Cosine / Kümeleme) tabanlı kod analizi."""

from __future__ import annotations

import ast
import difflib
import re
from dataclasses import dataclass, field
from itertools import combinations
from warnings import catch_warnings, filterwarnings

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BUILTINS = {
    "print",
    "input",
    "float",
    "int",
    "str",
    "len",
    "range",
    "list",
    "dict",
    "set",
    "tuple",
    "True",
    "False",
    "None",
    "abs",
    "sum",
    "min",
    "max",
    "round",
}


class _NormalizeStructure(ast.NodeTransformer):
    """Değişken / fonksiyon adlarını soyutlayarak algoritma iskeletini çıkarır."""

    def __init__(self) -> None:
        self._map: dict[str, str] = {}
        self._n = 0

    def _canon(self, name: str) -> str:
        if name in BUILTINS:
            return name
        if name not in self._map:
            self._map[name] = f"N{self._n}"
            self._n += 1
        return self._map[name]

    def visit_Name(self, node: ast.Name):
        return ast.copy_location(ast.Name(id=self._canon(node.id), ctx=node.ctx), node)

    def visit_arg(self, node: ast.arg):
        self.generic_visit(node)
        return ast.copy_location(ast.arg(arg=self._canon(node.arg), annotation=None), node)

    def visit_FunctionDef(self, node: ast.FunctionDef):
        self.generic_visit(node)
        return ast.copy_location(
            ast.FunctionDef(
                name=self._canon(node.name),
                args=node.args,
                body=node.body,
                decorator_list=[],
                returns=None,
                type_comment=None,
            ),
            node,
        )

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        self.generic_visit(node)
        return ast.copy_location(
            ast.AsyncFunctionDef(
                name=self._canon(node.name),
                args=node.args,
                body=node.body,
                decorator_list=[],
                returns=None,
                type_comment=None,
            ),
            node,
        )

    def visit_ClassDef(self, node: ast.ClassDef):
        self.generic_visit(node)
        return ast.copy_location(
            ast.ClassDef(
                name=self._canon(node.name),
                bases=node.bases,
                keywords=node.keywords,
                body=node.body,
                decorator_list=[],
            ),
            node,
        )

    def visit_Constant(self, node: ast.Constant):
        if isinstance(node.value, str):
            val: object = "STR"
        elif isinstance(node.value, bool):
            val = node.value
        elif isinstance(node.value, (int, float)):
            val = "NUM"
        elif node.value is None:
            val = None
        else:
            val = "CONST"
        return ast.copy_location(ast.Constant(value=val), node)


def _strip_docstrings(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(getattr(node.body[0], "value", None), ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:]


def structure_fingerprint(source: str) -> str:
    """Yorum ve isimlerden bağımsız AST iskeleti."""
    tree = ast.parse(source)
    _strip_docstrings(tree)
    normalized = _NormalizeStructure().visit(tree)
    ast.fix_missing_locations(normalized)
    return ast.dump(normalized, annotate_fields=False)


def token_document(source: str) -> str:
    """TF-IDF için AST iskeleti + ham token karışımı."""
    try:
        fp = structure_fingerprint(source)
    except SyntaxError:
        fp = ""
    # Kod token'ları (isimler dahil) — isim benzerliği için ek sinyal
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[+\-*/%=<>!]+|while|if|elif|else|def|match|case", source)
    return f"{fp}\n{' '.join(tokens)}"


def extract_identifiers(source: str) -> set[str]:
    """Kullanıcı tanımlı değişken / fonksiyon adlarını toplar."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set(re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", source)) - BUILTINS

    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            names.add(node.name)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Param)):
            names.add(node.id)
        elif isinstance(node, ast.Name) and node.id not in BUILTINS:
            names.add(node.id)
    return {n for n in names if n not in BUILTINS and not n.startswith("__")}


def similarity_ratio(a: str, b: str) -> float:
    if not a and not b:
        return 100.0
    return round(difflib.SequenceMatcher(None, a, b).ratio() * 100, 1)


def identifier_similarity(ids_a: set[str], ids_b: set[str]) -> float:
    if not ids_a and not ids_b:
        return 100.0
    if not ids_a or not ids_b:
        return 0.0
    jaccard = len(ids_a & ids_b) / len(ids_a | ids_b)
    seq = difflib.SequenceMatcher(
        None,
        " ".join(sorted(ids_a)),
        " ".join(sorted(ids_b)),
    ).ratio()
    return round(((jaccard + seq) / 2) * 100, 1)


@dataclass
class CodeSummary:
    dosya: str
    satir: int
    uygunluk: str
    yapi_ozeti: str
    kalite: str
    kume: int | None = None
    ai_yorum: str = ""
    hata: str | None = None


@dataclass
class PairReport:
    dosya_a: str
    dosya_b: str
    genel: float
    algoritma: float
    isimler: float
    ml_cosine: float
    aciklama: str
    risk: str
    kod_a: str
    kod_b: str
    ai_aciklama: str = ""


@dataclass
class AnalysisResult:
    summaries: list[CodeSummary]
    pairs: list[PairReport]
    alerts: list[PairReport]
    clusters: dict[int, list[str]] = field(default_factory=dict)
    cosine_matrix: np.ndarray | None = None
    file_order: list[str] = field(default_factory=list)
    sinif_ai_ozeti: str = ""
    ai_aktif: bool = False
    ai_kaynak: str = "ml_fallback"
    ai_hata: str | None = None
    ai_model: str | None = None


def summarize_code(filename: str, source: str) -> CodeSummary:
    """Hesap makinesi ödevine göre kural tabanlı özet üretir."""
    satir = len([ln for ln in source.splitlines() if ln.strip()])
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return CodeSummary(
            dosya=filename,
            satir=satir,
            uygunluk="Sözdizimi hatası",
            yapi_ozeti="Kod derlenemedi.",
            kalite="Düşük",
            hata=str(exc),
        )

    has_while = any(isinstance(n, ast.While) for n in ast.walk(tree))
    has_for = any(isinstance(n, ast.For) for n in ast.walk(tree))
    has_if = any(isinstance(n, ast.If) for n in ast.walk(tree))
    has_funcs = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    has_match = any(isinstance(n, ast.Match) for n in ast.walk(tree))
    has_dict = any(isinstance(n, ast.Dict) for n in ast.walk(tree))
    has_input = "input(" in source
    has_print = "print(" in source

    ops = []
    lower = source.lower()
    if "+" in source or "topla" in lower or "add" in lower:
        ops.append("toplama")
    if "-" in source or "cikar" in lower or "subtract" in lower:
        ops.append("çıkarma")
    if "*" in source or "carp" in lower or "multiply" in lower:
        ops.append("çarpma")
    if "/" in source or "bol" in lower or "divide" in lower:
        ops.append("bölme")
    ops = list(dict.fromkeys(ops))

    yapi_parcalari = []
    if has_while:
        yapi_parcalari.append("while döngüsü")
    if has_for:
        yapi_parcalari.append("for döngüsü")
    if has_match:
        yapi_parcalari.append("match-case")
    if has_dict:
        yapi_parcalari.append("sözlük (dict) mapping")
    if has_funcs:
        yapi_parcalari.append(f"fonksiyonlar ({', '.join(has_funcs[:5])})")
    if has_if and not has_match:
        yapi_parcalari.append("if-elif-else")
    if not has_while and not has_for:
        yapi_parcalari.append("döngüsüz / tek seferlik akış")

    yapi_ozeti = ", ".join(yapi_parcalari) if yapi_parcalari else "Basit sıralı kod"
    if ops:
        yapi_ozeti += f"; işlemler: {', '.join(ops)}"
    else:
        yapi_ozeti += "; işlemler belirsiz"

    if has_input and has_print and len(ops) >= 3:
        uygunluk = "Ödeve uygun"
    elif has_input and has_print:
        uygunluk = "Kısmen uygun"
    else:
        uygunluk = "Eksik / şüpheli"

    if has_funcs and has_while and len(ops) >= 4:
        kalite = "İyi — modüler ve tekrarlı kullanım"
    elif has_match and has_dict:
        kalite = "İyi — modern ve özgün şablon"
    elif has_while and has_if and len(ops) >= 4:
        kalite = "Orta — klasik döngü + koşullar"
    elif not has_while and not has_for:
        kalite = "Zayıf — döngü yok, tek işlem"
    else:
        kalite = "Orta"

    return CodeSummary(
        dosya=filename,
        satir=satir,
        uygunluk=uygunluk,
        yapi_ozeti=yapi_ozeti,
        kalite=kalite,
    )


def build_ml_similarity(
    files: dict[str, str],
) -> tuple[list[str], np.ndarray, dict[int, list[str]], dict[str, int]]:
    """TF-IDF + cosine benzerlik ve AgglomerativeClustering kümeleri."""
    names = list(files.keys())
    if not names:
        return [], np.zeros((0, 0)), {}, {}

    docs = [token_document(files[n]) for n in names]
    vectorizer = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"(?u)\b\w+\b",
        min_df=1,
        lowercase=True,
    )
    with catch_warnings():
        filterwarnings("ignore")
        matrix = vectorizer.fit_transform(docs)

    cosine = cosine_similarity(matrix)
    # Sayısal kararlılık
    cosine = np.clip(cosine, 0.0, 1.0)

    n = len(names)
    if n == 1:
        labels = np.array([0])
    else:
        # Mesafe = 1 - cosine; benzer kodlar aynı kümede
        distance = np.clip(1.0 - cosine, 0.0, 1.0)
        np.fill_diagonal(distance, 0.0)
        # Küme sayısı: 2..min(4, n)
        n_clusters = max(2, min(4, n)) if n >= 2 else 1
        if n_clusters >= n:
            n_clusters = max(1, n - 1) if n > 1 else 1
        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric="precomputed",
            linkage="average",
        )
        labels = model.fit_predict(distance)

    clusters: dict[int, list[str]] = {}
    file_to_cluster: dict[str, int] = {}
    for name, lab in zip(names, labels):
        cid = int(lab)
        clusters.setdefault(cid, []).append(name)
        file_to_cluster[name] = cid

    return names, cosine, clusters, file_to_cluster


def compare_pair(
    name_a: str,
    code_a: str,
    name_b: str,
    code_b: str,
    structure_weight: float,
    name_weight: float,
    ml_cosine: float = 0.0,
) -> PairReport:
    """İki kodu AST + isim + ML cosine ile karşılaştırır."""
    try:
        fp_a = structure_fingerprint(code_a)
        fp_b = structure_fingerprint(code_b)
        algo = similarity_ratio(fp_a, fp_b)
    except SyntaxError:
        algo = 0.0

    ids_a = extract_identifiers(code_a)
    ids_b = extract_identifiers(code_b)
    names = identifier_similarity(ids_a, ids_b)

    # Genel skor: yapı/isim ağırlığı + ML cosine katkısı
    w_s = structure_weight / 100.0
    w_n = name_weight / 100.0
    klasik = algo * w_s + names * w_n
    # ML cosine %0-100; genel skorda %40 klasik ağırlıklı karışım
    genel = round(0.6 * klasik + 0.4 * (ml_cosine * 100), 1)

    if genel >= 75 and algo >= 85 and names < 60:
        aciklama = (
            f"Değişken isimleri farklı olmasına rağmen algoritma iskeleti "
            f"%{algo:.0f} aynı (TF-IDF cosine %{ml_cosine * 100:.0f}) olduğu için "
            "kopya şüphesi yüksek."
        )
        risk = "Yüksek"
    elif genel >= 80:
        aciklama = (
            f"Hem yapı (%{algo:.0f}) hem ML cosine (%{ml_cosine * 100:.0f}) hem isim "
            f"(%{names:.0f}) benzerliği yüksek; yakın çalışma veya kopya olasılığı var."
        )
        risk = "Yüksek"
    elif genel >= 55:
        aciklama = (
            f"Orta düzey benzerlik (AST %{algo:.0f}, TF-IDF %{ml_cosine * 100:.0f}, "
            f"isim %{names:.0f}). Ortak ödev şablonu da olabilir."
        )
        risk = "Orta"
    else:
        aciklama = (
            f"Yapı (%{algo:.0f}), TF-IDF (%{ml_cosine * 100:.0f}) ve isim (%{names:.0f}) "
            "benzerliği düşük; özgün çözüm izlenimi veriyor."
        )
        risk = "Düşük"

    return PairReport(
        dosya_a=name_a,
        dosya_b=name_b,
        genel=genel,
        algoritma=algo,
        isimler=names,
        ml_cosine=round(ml_cosine * 100, 1),
        aciklama=aciklama,
        risk=risk,
        kod_a=code_a,
        kod_b=code_b,
    )


def analyze_submission(
    files: dict[str, str],
    structure_weight: float = 70.0,
    name_weight: float = 30.0,
    alert_threshold: float = 70.0,
) -> AnalysisResult:
    """AST + ML analizi (TF-IDF, cosine, kümeleme). Gemini ayrı katmanda eklenir."""
    summaries = [summarize_code(name, src) for name, src in files.items()]
    names, cosine, clusters, file_to_cluster = build_ml_similarity(files)

    for s in summaries:
        s.kume = file_to_cluster.get(s.dosya)

    index = {n: i for i, n in enumerate(names)}
    pairs: list[PairReport] = []
    for (na, ca), (nb, cb) in combinations(files.items(), 2):
        i, j = index[na], index[nb]
        ml_cos = float(cosine[i, j]) if cosine.size else 0.0
        pairs.append(
            compare_pair(na, ca, nb, cb, structure_weight, name_weight, ml_cosine=ml_cos)
        )
    pairs.sort(key=lambda p: p.genel, reverse=True)
    alerts = [p for p in pairs if p.genel >= alert_threshold or p.risk == "Yüksek"]

    return AnalysisResult(
        summaries=summaries,
        pairs=pairs,
        alerts=alerts,
        clusters=clusters,
        cosine_matrix=cosine,
        file_order=names,
    )


def attach_ai_review(
    result: AnalysisResult,
    files: dict[str, str],
    api_key: str | None = None,
) -> AnalysisResult:
    """Gemini veya ML yedek yorumlarını analiz sonucuna ekler."""
    from modules.ai_reviewer import review_with_ai

    ai = review_with_ai(
        files,
        result.summaries,
        result.alerts,
        result.clusters,
        api_key=api_key,
    )
    for s in result.summaries:
        s.ai_yorum = ai.ogrenci_yorumlari.get(s.dosya, "")
    for p in result.pairs:
        p.ai_aciklama = ai.cift_yorumlari.get((p.dosya_a, p.dosya_b), "")
    for p in result.alerts:
        p.ai_aciklama = ai.cift_yorumlari.get((p.dosya_a, p.dosya_b), p.ai_aciklama)

    result.sinif_ai_ozeti = ai.sinif_ozeti
    result.ai_aktif = ai.aktif
    result.ai_kaynak = ai.kaynak
    result.ai_hata = ai.hata
    result.ai_model = ai.kullanilan_model
    return result

