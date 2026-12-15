import pytest

from src.dates import extract_date_spans


def _texts(text: str) -> list[str]:
    spans = extract_date_spans(text)
    for sp in spans:
        assert sp["label"] == "DATE"
        assert text[sp["start"]:sp["end"]] == sp["text"]
    assert spans == sorted(spans, key=lambda s: s["start"])
    for a, b in zip(spans, spans[1:]):
        assert a["end"] <= b["start"]
    return [sp["text"] for sp in spans]


@pytest.mark.parametrize(
    "text,expected",
    [
        # 1. Day + Month (+ optional Year + optional il...)
        ("Tədbir 3 dekabr 2026 tarixində olacaq.", ["3 dekabr 2026"]),
        ("Qərar 3 dekabr 2026-cı ildə qəbul edildi.", ["3 dekabr 2026-cı ildə"]),
        ("Görüş 15 martda baş tutacaq.", ["15 martda"]),
        ("20 yanvar hüzn günüdür.", ["20 yanvar"]),
        ("Zəfər 8 noyabr 2020-ci il tarixində qeyd olunur.", ["8 noyabr 2020-ci il"]),
        ("28 may 1918-ci ilin mühüm hadisəsi idi.", ["28 may 1918-ci ilin"]),
        ("İmtahan 1 iyunda və 19 aprelə qədər keçirilir.", ["1 iyunda", "19 aprelə"]),
        ("05 avqustdan 31 dekabra kimi işləyir.", ["05 avqustdan", "31 dekabra"]),
        # Case-insensitive & Azerbaijani İ/I uppercase
        ("20 YANVAR və 10 İYUL tarixləri.", ["20 YANVAR", "10 İYUL"]),
        ("3 DEKABR 2026-CI İLDƏ və 8 NOYABR 2020-Cİ İL.", ["3 DEKABR 2026-CI İLDƏ", "8 NOYABR 2020-Cİ İL"]),
        ("15 MARTDA konfrans var.", ["15 MARTDA"]),
        # 2. Month + Day possessive and Month + ay...
        ("Mərasim dekabrın 8-də keçiriləcək.", ["dekabrın 8-də"]),
        ("Faciə yanvarın 20-si baş verib.", ["yanvarın 20-si"]),
        ("Aprelin 4-dən etibarən qayda qüvvəyə minir.", ["Aprelin 4-dən"]),
        ("Mayın 28-i və iyunun 15-dən sonra.", ["Mayın 28-i", "iyunun 15-dən"]),
        ("DEKABRIN 8-DƏ iclas olacaq.", ["DEKABRIN 8-DƏ"]),
        ("Səfər dekabr ayında planlaşdırılır.", ["dekabr ayında"]),
        ("2026-cı ilin mart ayında hesabat veriləcək.", ["2026-cı ilin mart ayında"]),
        ("2026-cı ilin dekabrın 8-də qərar çıxdı.", ["2026-cı ilin dekabrın 8-də"]),
        ("Fevral ayı və iyul ayından etibarən.", ["Fevral ayı", "iyul ayından"]),
        # 3. Numeric dates
        ("Doğum tarixi: 04.04.1995.", ["04.04.1995"]),
        ("Müqavilə 12/03/2026 tarixində imzalandı.", ["12/03/2026"]),
        ("Buraxılış 2026-12-08 günüdür.", ["2026-12-08"]),
        ("Tarix — 04.04.1995-ci ildə qeydə alınıb.", ["04.04.1995-ci ildə"]),
        ("(12/03/2026-cı ilin) sənədi.", ["12/03/2026-cı ilin"]),
        ("4.4.1995 tarixli əmr.", ["4.4.1995"]),
        # 4. Year / year-range with ordinal suffix
        ("Layihə 2026-cı ildə bitəcək.", ["2026-cı ildə"]),
        ("1990-cı illərdə vəziyyət çətin idi.", ["1990-cı illərdə"]),
        ("Proqram 2025–2026-cı illərdə icra olunur.", ["2025–2026-cı illərdə"]),
        ("2025-2026-cı illərdə təhsil islahatı.", ["2025-2026-cı illərdə"]),
        ("1918-ci ilin may ayında Cümhuriyyət quruldu.", ["1918-ci ilin may ayında"]),
        ("1918-ci ilin hadisələri.", ["1918-ci ilin"]),
        ("2026-CI İLDƏ yeni mərhələ.", ["2026-CI İLDƏ"]),
        # 5. Centuries
        ("Bina XIX əsrdə tikilib.", ["XIX əsrdə"]),
        ("XX əsrin ədəbiyyatı zəngindir.", ["XX əsrin"]),
        ("XXI əsr texnologiya dövrüdür.", ["XXI əsr"]),
        ("Biz 21-ci əsrdə yaşayırıq.", ["21-ci əsrdə"]),
        ("19-cu əsrin ortalarında və xix əsrdə.", ["19-cu əsrin", "xix əsrdə"]),
        ("XIX–XX əsrlərdə memarlıq.", ["XIX–XX əsrlərdə"]),
    ],
)
def test_extract_date_spans_positive(text, expected):
    assert _texts(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Dünən və bu gün hava yaxşı idi.",
        "Sabah, keçən il və gələn həftə barədə danışdıq.",
        "Bu iş 3 il, 5 gün və ya 2 ay çəkəcək.",
        "10 il ərzində temperatur 40 dərəcə qalxdı.",
        "Təhsilin 3-cü ildə nəticələri açıqlandı.",
        "2009 Avroviziya Mahnı Müsabiqəsi Bakıda izlənildi.",
        "UEFA Çempionlar Liqası 1998/1999 mövsümü yaddaqalan idi.",
        "Bakı 2015 Avropa Oyunları böyük maraq doğurdu.",
        "Sadəcə 1995 və 2026 rəqəmləri.",
        "Server ünvanı 192.168.1.1 və versiya 3.5.2.",
        "Kod 123-2026-12-08 və 104.04.1995 deyil.",
        "15 mayak və 20 martınız.",
        "Bu halda may və ya mart sözü fərqlidir.",
    ],
)
def test_extract_date_spans_negative(text):
    assert extract_date_spans(text) == []


def test_extract_date_spans_offsets_and_multiple():
    s = "Bakı — 04.04.1995-ci ildə; sonra 3 dekabr 2026 və XXI əsr."
    spans = extract_date_spans(s)
    assert [sp["text"] for sp in spans] == ["04.04.1995-ci ildə", "3 dekabr 2026", "XXI əsr"]
    assert spans[0] == {"text": "04.04.1995-ci ildə", "label": "DATE", "start": 7, "end": 25}
    assert spans[1] == {"text": "3 dekabr 2026", "label": "DATE", "start": 33, "end": 46}
    assert spans[2] == {"text": "XXI əsr", "label": "DATE", "start": 50, "end": 57}
