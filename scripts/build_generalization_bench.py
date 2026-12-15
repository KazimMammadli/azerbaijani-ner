"""Build curated Azerbaijani NER generalization benchmarks (val + test + MANIFEST)."""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audit import entity_overlap, exact_overlap, extract_spans, template_overlap
from src.data import read_conll
from src.negatives import load_negatives, sha256_file
from src.text import _TOKEN, az_lower, normalize

BENCH_DIR = ROOT / "data" / "benchmarks"
QUOTE_BRACKETS = {'"', "'", "«", "»", "(", ")"}
_MARKUP_RE = re.compile(r"\[(PER|ORG|LOC):\s*([^\[\]]+?)\]")


def az_upper(s: str) -> str:
    """Uppercase Azerbaijani text preserving dotted İ and dotless I."""
    return s.replace("i", "İ").replace("ı", "I").upper()


def parse_annotated(markup: str) -> tuple[str, list[str], list[str]]:
    """Parse inline `[LABEL: span]` markup into (plain_text, tokens, iob2_tags)."""
    plain_parts: list[str] = []
    spans: list[tuple[int, int, str]] = []
    pos = 0
    cursor = 0

    for m in _MARKUP_RE.finditer(markup):
        before = normalize(markup[cursor : m.start()])
        plain_parts.append(before)
        pos += len(before)

        label = m.group(1)
        ent_text = normalize(m.group(2))
        if any(q in ent_text for q in QUOTE_BRACKETS):
            raise ValueError(f"Quote or bracket inside entity span is forbidden (§3.4): {ent_text!r}")

        start = pos
        plain_parts.append(ent_text)
        pos += len(ent_text)
        end = pos
        spans.append((start, end, label))
        cursor = m.end()

    tail = normalize(markup[cursor:])
    plain_parts.append(tail)
    plain_text = "".join(plain_parts)

    if "[" in plain_text or "]" in plain_text:
        raise ValueError(f"Unparsed bracket left in text: {plain_text!r}")

    tok_matches = list(_TOKEN.finditer(plain_text))
    tokens = [m.group(0) for m in tok_matches]
    tags = ["O"] * len(tokens)

    for ent_s, ent_e, label in spans:
        covered: list[int] = []
        for idx, tm in enumerate(tok_matches):
            ts, te = tm.start(), tm.end()
            if te <= ent_s or ts >= ent_e:
                continue
            if ts < ent_s or te > ent_e:
                raise ValueError(
                    f"Partial token overlap in {plain_text!r}: token {tm.group(0)!r} vs span ({ent_s}, {ent_e})"
                )
            covered.append(idx)
        if not covered:
            raise ValueError(f"Empty entity span in {plain_text!r}")
        if tok_matches[covered[0]].start() != ent_s or tok_matches[covered[-1]].end() != ent_e:
            raise ValueError(f"Entity span boundary mismatch in {plain_text!r}")
        for offset, tok_idx in enumerate(covered):
            if tokens[tok_idx] in QUOTE_BRACKETS:
                raise ValueError(f"Quote/bracket token inside entity: {tokens[tok_idx]!r}")
            tags[tok_idx] = f"{'B' if offset == 0 else 'I'}-{label}"

    return plain_text, tokens, tags


# ---------------------------------------------------------------------------
# VAL SPLIT (100 sentences: 25 per domain)
# Completely disjoint entities, people, places, orgs, and templates from TEST.
# ---------------------------------------------------------------------------

VAL_NEWS_OFFICIAL = [
    "Prezident [PER: İlham Əliyev] [LOC: Şuşa şəhərində] yeni məktəbin açılışında iştirak etdi.",
    "[ORG: Azərbaycan Respublikasının Elm və Təhsil Nazirliyi] ali məktəblərə qəbul qaydalarını yenilədi.",
    "[ORG: Mərkəzi Bankın] sədri [PER: Taleh Kazımov] inflyasiya proqnozları barədə açıqlama verdi.",
    "[ORG: SOCAR-ın] mühəndisləri [LOC: Xəzər dənizində] növbəti kəşfiyyat quyusunu istismara buraxdılar.",
    "[ORG: BMT-nin] xüsusi nümayəndəsi [LOC: Bakıda] keçirilən iqlim forumunda məruzə ilə çıxış etdi.",
    "İqtisadiyyat naziri [PER: Mikayıl Cabbarov] [ORG: Dövlət Neft Fondunun] illik hesabatını təqdim etdi.",
    "Tələbələr [ORG: BDU-da] təşkil olunan elmi konfransda yeni tədqiqatlarını nümayiş etdirdilər.",
    '"[ORG: Qarabağ]" komandası [LOC: Ağdamda] keçiriləcək yoldaşlıq görüşünə hazırlığı tamamladı.',
    "Baş prokuror [PER: Kamran Əliyev] [LOC: Zəngilan rayonunda] yerli sakinlərlə qəbul keçirdi.",
    "[ORG: ASAN xidmət] mərkəzlərində vətəndaşlara göstərilən elektron xidmətlərin sayı artırıldı.",
    "[ORG: Azərbaycan Hava Yolları QSC-nin] təyyarəsi [LOC: Füzuli rayonuna] ilk müntəzəm reysi yerinə yetirdi.",
    "Nazir [PER: Emin Əmrullayev] [ORG: Azərbaycan Dövlət İqtisad Universitetinin] tələbələri ilə görüşdü.",
    "[ORG: PAŞA Bank ASC-nin] dəstəyi ilə kiçik sahibkarlar üçün güzəştli kredit xətti açıldı.",
    "[ORG: Dövlət Gömrük Komitəsinin] əməkdaşları sərhəd keçid məntəqəsində qaçaqmalçılıq cəhdinin qarşısını aldılar.",
    "Professor [PER: Nərgiz Paşayeva] [ORG: Azərbaycan Milli Elmlər Akademiyasında] keçirilən simpoziuma rəhbərlik etdi.",
    "[ORG: Azərenerji ASC] [LOC: Laçında] yeni yarımstansiyanın tikintisini başa çatdırdı.",
    "[ORG: Rəqəmsal İnkişaf və Nəqliyyat Nazirliyinin] nümayəndələri [PER: Rəşad Nəbiyev] ilə birgə layihəni müzakirə etdilər.",
    "[ORG: Kapital Bank-ın] filial şəbəkəsi [LOC: Qəbələ şəhərində] müştərilər üçün xidmət sahəsini genişləndirdi.",
    "Səfir [PER: Ceyhun Bayramov] [LOC: Türkiyə] rəsmiləri ilə ikitərəfli əməkdaşlıq sənədini imzaladı.",
    "[ORG: Dövlət Turizm Agentliyi] [LOC: Şamaxıda] yeni turizm marşrutunun təqdimatını keçirdi.",
    "[ORG: Azərsu ASC] [LOC: Kür çayının] sahilində yerləşən təmizləyici qurğuların gücünü artırdı.",
    "Rəhbər [PER: Vüqar Qurbanov] [ORG: TƏBİB-in] region xəstəxanalarında apardığı islahatlardan danışdı.",
    "[ORG: Sumqayıt Kimya Sənaye Parkında] fəaliyyət göstərən müəssisələr ixrac həcmini yüksəltdilər.",
    "[ORG: Azəriqaz İstehsalat Birliyi] [LOC: Azərbaycan] ərazisində qaz təchizatı xətlərini yenilədi.",
    "Direktor [PER: Tural Rəhimov] [ORG: Bakı Şəhər İcra Hakimiyyətinin] abadlıq proqramını təsdiqlədi.",
]

VAL_INFORMAL_LOWERCASE = [
    "sabah [PER: rəşad quliyev] [ORG: kapital bank-ın] [LOC: gəncə] filialına gedəcək.",
    "[ORG: bakı dövlət universitetinin] qarşısında axşamüstü görüşək?",
    "[ORG: azərgold-da] gənc mühəndislər üçün yeni vakansiya açılıb?",
    "dünən [PER: aysel nəbiyeva] [LOC: sumqayıt] vağzalından qatarla yola düşdü.",
    "[ORG: bravo supermarketlər şəbəkəsinin] yaxınlığındakı dayanacaqda gözləyirəm.",
    "mənə [PER: elmir babayevin] telefon nömrəsini göndərə bilərsən?",
    "bu yay [LOC: xəzər dənizi] sahilindəki istirahət mərkəzinə gedəcəyik.",
    "[ORG: azercell] tətbiqində balansımı yoxlaya bilmirəm, kömək elə.",
    "[PER: nigar məmmədova] [ORG: ümid xeyriyyə cəmiyyətinə] könüllü kimi qoşulub.",
    "[LOC: şamaxı] yolunda hava dumanlıdır, ehtiyatlı sürün.",
    "[ORG: bakı ali neft məktəbində] keçirilən tədbirə [PER: tural əsgərov] da gəlmişdi.",
    "sən [ORG: unec-in] əsas binasına hansı avtobusla gedirsən?",
    "[LOC: qusar] kəndlərində qar yağıb, yollar buz bağlayıb.",
    "[PER: kamal mustafayev] indi [ORG: paşa sığorta] şirkətində işləyir.",
    "[LOC: nizami küçəsində] yerləşən kitab mağazası saat neçəyə kimi açıqdır?",
    "[ORG: baku bus] avtobuslarının gediş haqqı dəyişib?",
    "bizim qonşu [PER: səadət xala] [LOC: göyçayda] bağ evi alıb.",
    "[ORG: baku electronics] mağazasından aldığımız noutbuk sabah çatdırılacaq.",
    "[PER: murad cəfərov] [ORG: kəpəz] klubunun oyununa bilet tapıb.",
    "[LOC: ismayıllıda] qaldığımız otel meşəyə çox yaxın idi.",
    "[ORG: abb bankın] mobil əlavəsində köçürmə komissiyası nə qədərdir?",
    "müəllimə [PER: günel kərimova] tapşırıqları elektron poçtla göndərdi.",
    "[LOC: abşeron yarımadasında] küləkli hava şəraiti davam edir.",
    "[ORG: kontakt home] filialında endirim kampaniyası hələ bitməyib?",
    "[PER: orxan vəliyev] [LOC: ağdaşdan] təzə meyvə göndərib.",
]

VAL_ALLCAPS_OFFICIAL = [
    # 15 with entities
    az_upper("[ORG: AZƏRBAYCAN RESPUBLİKASI MƏRKƏZİ BANKININ] İDARƏ HEYƏTİNİN QƏRARI"),
    az_upper("[ORG: BAKI DÖVLƏT UNİVERSİTETİNİN] REKTORUNUN ƏMRİ"),
    az_upper("[LOC: ŞUŞA ŞƏHƏRİNDƏ] YENİ İNFRASTRUKTUR LAYİHƏSİNİN TƏSDİQİ HAQQINDA"),
    az_upper("[ORG: DÖVLƏT GÖMRÜK KOMİTƏSİNİN] SƏDRİ [PER: ŞAHİN BAĞIROVUN] ÇIXIŞI"),
    az_upper("[ORG: AZƏRBAYCAN RESPUBLİKASININ İQTİSADİYYAT NAZİRLİYİ] YANINDA VERGİ XİDMƏTİ"),
    az_upper("[LOC: NAXÇIVAN MUXTAR RESPUBLİKASINDA] İQTİSADİ İSLAHATLAR PROQRAMI"),
    az_upper("[ORG: PAŞA HOLDİNQ] ŞİRKƏTLƏR QRUPUNUN İLLİK MALİYYƏ HESABATI"),
    az_upper("[ORG: BMT-NİN] İQLİM DƏYİŞİKLİYİ KONFRANSINA HAZIRLIQ PLANI"),
    az_upper("[LOC: XƏZƏR DƏNİZİNİN] EKOLOJİ VƏZİYYƏTİ İLƏ BAĞLI KOMİSSİYA"),
    az_upper("[PER: İLHAM ƏLİYEV] [ORG: SOCAR-IN] RƏHBƏR HEYƏTİNİ QƏBUL ETDİ"),
    az_upper("[ORG: ELM VƏ TƏHSİL NAZİRLİYİNİN] QƏBUL KOMİSSİYASI MƏLUMAT YAYDI"),
    az_upper("[LOC: TƏRTƏR RAYONUNDA] AVTOMOBİL YOLLARININ TİKİNTİSİ SƏRƏNCAMI"),
    az_upper("[ORG: AZƏRSU ASC-NİN] TEXNİKİ ŞURASININ NÖVBƏTİ İCLASI"),
    az_upper("[PER: MİKAYIL CABBAROV] [LOC: İSTANBUL] FORUMUNDA NİTQ SÖYLƏDİ"),
    az_upper("[ORG: ASAN XİDMƏT] ŞƏBƏKƏSİNİN SƏYYAR BRİQADALARI [LOC: QAZAXDA]"),
    # 10 entity-free headers
    az_upper("MÜQAVİLƏNİN PREDMETİ VƏ ÜMUMİ MÜDDƏALAR"),
    az_upper("TƏRƏFLƏRİN HÜQUQ VƏ VƏZİFƏLƏRİ"),
    az_upper("YEKUN MÜDDƏALAR VƏ QÜVVƏYƏ MİNMƏ QAYDASI"),
    az_upper("MALİYYƏ HESABLAŞMALARI VƏ ÖDƏNİŞ ŞƏRTLƏRİ"),
    az_upper("MƏXFİLİK ÖHDƏLİYİ VƏ MƏLUMAT TƏHLÜKƏSİZLİYİ"),
    az_upper("MÜBAHİSƏLƏRİN HƏLLİ VƏ ARBİTRAJ PROSEDURU"),
    az_upper("TEXNİKİ TƏLƏBLƏR VƏ KEYFİYYƏT STANDARTLARI"),
    az_upper("FORS-MAJOR HALLARI VƏ MƏSULİYYƏTİN MƏHDUDLAŞDIRILMASI"),
    az_upper("ƏMƏYİN MÜHAFİZƏSİ VƏ SANİTARİYA QAYDALARI"),
    az_upper("SƏNƏDLƏŞDİRMƏ VƏ ARXİVLƏŞDİRMƏ TƏLİMATI"),
]

VAL_HARD_NEGATIVES = [
    "Maddə 12. Müqavilə imzalandığı gündən qüvvəyə minir.",
    "Dünən «Yeddi gözəl» baletinə baxdıq.",
    '"Arşın mal alan" musiqili komediyası tamaşaçılar tərəfindən alqışlandı.',
    "Yazda Novruz bayramı ölkə boyu təntənə ilə qeyd edilir.",
    "2009 Avroviziya Mahnı Müsabiqəsi televiziya vasitəsilə milyonlarla insan tərəfindən izlənildi.",
    "Qədim Etrusklar yarımadada məskunlaşaraq öz mədəniyyətlərini yaratmışdılar.",
    "Tələbələr İngilis dili və Alman dili kurslarına böyük maraqla yazıldılar.",
    "Bu rübdə ÜDM və ƏDV göstəriciləri üzrə sabit artım qeydə alınıb.",
    "Prezident və Baş nazir səlahiyyətlərinin bölgüsü konstitusiya ilə tənzimlənir.",
    'Müəllif «Leyli və Məcnun» poemasında dərin fəlsəfi fikirlər ifadə etmişdir.',
    "Paytaxt küçələrində Kilsə binasının bərpası barədə müzakirələr aparılır.",
    "Xəstəxananın laboratoriyasında DNT və RNT analizləri müasir avadanlıqla aparılır.",
    "Qədim Şumerlər gil lövhələr üzərində mixi yazı sistemini yaratmışdılar.",
    "Şirkətin proqramçıları yeni API və JSON formatında sənədləşmə hazırladılar.",
    'Festival çərçivəsində "O olmasın, bu olsun" filmi yenidən nümayiş etdirildi.',
    "Müəllim dərsdə Səfərbərlik və Hərbi Xidmət anlayışlarını izah etdi.",
    "Bəzi tədqiqatçılar Albanlar tayfasının tarixi irsini araşdırırlar.",
    "Yeni qanun layihəsinin Fəsil IV hissəsində vergi güzəştləri göstərilir.",
    "Səfir və konsul vəzifələrinin icrası diplomatik xidmət haqqında qanunla müəyyənləşir.",
    "Müştərilər PDF və CSV fayllarını sistemə birbaşa yükləyə bilərlər.",
    "Qışda Qurban bayramı və Ramazan bayramı günlərində qeyri-iş günləri elan olunur.",
    'Dram teatrında «Koroğlu» operasının premyerası böyük anşlaqla keçdi.',
    "Akademik və professor elmi adlarının verilməsi xüsusi komissiya tərəfindən yoxlanılır.",
    "Məruzədə İKT sektorunun inkişafı və Sİ texnologiyalarının tətbiqi vurğulandı.",
    "Bənd 5.4 üzrə öhdəliklərin yerinə yetirilməsi Tərəflərin qarşılıqlı razılığı ilə uzadılır.",
]


# ---------------------------------------------------------------------------
# TEST SPLIT (100 sentences: 25 per domain)
# Completely disjoint entities, people, places, orgs, and templates from VAL.
# ---------------------------------------------------------------------------

TEST_NEWS_OFFICIAL = [
    "[ORG: NATO-nun] nümayəndə heyəti [LOC: Gəncədə] yerləşən hərbi hissəyə baxış keçirdi.",
    "Rektor [PER: Fariz İsmayılov] [ORG: ADA Universitetinin] yeni tədris korpusunu tələbələrə təqdim etdi.",
    "[ORG: DOST Agentliyinin] direktoru [PER: Fərid Məmmədov] sosial müdafiə mexanizmlərindən bəhs etdi.",
    "[ORG: Azərbaycan Respublikasının Səhiyyə Nazirliyi] tibb müəssisələri üçün əlavə avadanlıq sifariş verdi.",
    "Komanda [LOC: Sumqayıtda] baş tutan qarşılaşmada \"[ORG: Neftçi]\" klubuna qalib gəldi.",
    "Mütəxəssis [PER: Səbinə Əliyeva] [ORG: Azərkosmos-un] peyk görüntülərinin kənd təsərrüfatındakı rolunu izah etdi.",
    "[ORG: Azərbaycan Dəmir Yolları QSC-nin] sürət qatarı [LOC: Lənkəran rayonunda] yeni dayanacaqda saxladı.",
    "Nazir [PER: Zaur Həsənov] [ORG: Ekologiya və Təbii Sərvətlər Nazirliyinin] meşəsalma təşəbbüsünü dəstəklədi.",
    "[ORG: Xalq Bank-ın] idarə heyəti [LOC: Mingəçevir şəhərində] sahibkarlarla kredit şərtlərini müzakirə etdi.",
    "[ORG: Dövlət Miqrasiya Xidmətinin] sədri [PER: Vüsal Hüseynov] əcnəbi mütəxəssislər üçün qaydaları şərh etdi.",
    "[ORG: Kənd Təsərrüfatı Nazirliyi] [LOC: Bərdədə] pambıq yığımı mövsümünə hazırlıq işlərini yoxladı.",
    "Maliyyəçi [PER: Fuad Nəzərov] [ORG: Maliyyə Nazirliyi] tərəfindən hazırlanan büdcə layihəsini təhlil etdi.",
    "[ORG: Bakı Metropoliteni QSC] sərnişin axınını tənzimləmək üçün qatarların intervalını azaltdı.",
    "[ORG: Aztelekom MMC-nin] briqadaları [LOC: Quba rayonuna] fiber-optik internet xətti çəkdilər.",
    "Müəllim [PER: Kəmalə İsmayılova] [ORG: ADNSU-da] keçirilən mühəndislik sərgisində birinci yerə layiq görüldü.",
    "[ORG: Dövlət Statistika Komitəsi] [LOC: Gürcüstan] ilə ticarət dövriyyəsinin artdığını bildirdi.",
    "[ORG: Azərbaycan Memarlıq və İnşaat Universitetində] [LOC: Şəki şəhərində] bərpa olunan abidələr barədə seminar keçirildi.",
    "[ORG: Gəncə Avtomobil Zavodunun] istehsal etdiyi traktorlar [LOC: Qazaxıstan] bazarına ixrac olundu.",
    "Diplomat [PER: Rövşən Bağırov] [ORG: Avropa İttifaqının] enerji tərəfdaşlığı proqramı çərçivəsində görüşlər apardı.",
    "[ORG: UNESCO-nun] ekspert qrupu [LOC: Kəlbəcər rayonunda] tarixi məbədlərin vəziyyətini qiymətləndirdi.",
    "[ORG: BP Azərbaycan] şirkəti [LOC: Araz çayının] yaxınlığında günəş elektrik stansiyası layihəsinə sərmayə qoydu.",
    "Analitik [PER: Günay Tağıyeva] [ORG: Əmək və Əhalinin Sosial Müdafiəsi Nazirliyinin] məşğulluq proqramını dəyərləndirdi.",
    "[ORG: Bakı Beynəlxalq Dəniz Ticarət Limanının] yükdaşıma göstəriciləri əhəmiyyətli dərəcədə yüksəldi.",
    "[ORG: Azərbaycan İpoteka və Kredit Zəmanət Fondunun] vasitəsilə yüzlərlə ailə mənzil sahibi oldu.",
    "Hüquqşünas [PER: Pərviz Süleymanov] [ORG: Vəkillər Kollegiyasının] regional bürosunun açılışında nitq söylədi.",
]

TEST_INFORMAL_LOWERCASE = [
    "axşam [PER: elvin şahbazov] [ORG: rabitəbank-ın] [LOC: kürdəmir] şöbəsindən arayış götürəcək.",
    "[ORG: azərbaycan tibb universitetinin] kitabxanası şənbə günləri işləyir?",
    "[ORG: bakcell] müştəri xidmətlərinə zəng çatmadı, [PER: ləman qasımova] dedi ki, növbə var.",
    "keçən həftə [LOC: qaxda] yaşayan qohumlarımıza baş çəkdik.",
    "[ORG: araz supermarket] qarşısında park yeri tapmaq mümkün deyil.",
    "zəhmət olmasa [PER: samir ələkbərovun] ünvanını mənə yaz.",
    "yayda [LOC: göygöl] ətrafında düşərgə qurmağı planlaşdırırıq.",
    "[ORG: nar mobile] internet paketi yenilənmədi, balansda pul var idi.",
    "[PER: nəzrin balayeva] [ORG: yaşat fondu] üçün könüllü tərcümə edir.",
    "[LOC: şirvan] düzündə istilər düşüb, suvarma başlayıb.",
    "[ORG: xəzər universitetində] magistratura qəbulu nə vaxt başlayır?",
    "[PER: cavidan rüstəmov] [ORG: sabaha] qarşı oyunda iki qol vurdu.",
    "[LOC: masallıda] isti su sanatoriyasına getmək üçün bilet almışıq.",
    "[ORG: accessbank] filialında kredit rəsmiləşdirmək nə qədər vaxt aparır?",
    "[LOC: fəvvarələr meydanında] dostlarla kofe içirik, gəl qoşul.",
    "[ORG: azərpoçt] bağlamanı hələ [LOC: şabran] şöbəsinə çatdırmayıb.",
    "[PER: fidan məlikova] [ORG: irşad] mağazasından telefon sifariş etdi.",
    "[LOC: tovuzdan] gələn avtobus saat beşdə çatacaq.",
    "[ORG: yelo bank] kartını hansı bankomatdan komissiyasız çıxarmaq olar?",
    "[PER: babək nərimanov] [ORG: neptun] anbarında logistika üzrə çalışır.",
    "[LOC: cəlilabad] bazarında üzüm qiymətləri ucuzlaşıb.",
    "həkim [PER: zeynəb sultanova] sabah klinikanın ikinci mərtəbəsində olacaq.",
    "[LOC: talış dağlarında] yaz yağışları torpağı canlandırıb.",
    "[ORG: bolt] sürücüsü [LOC: neftçilər prospektində] gözlədiyini yazdı.",
    "[PER: rauf xəlilov] [ORG: standart sığorta] sənədlərini bu gün təhvil verdi.",
]

TEST_ALLCAPS_OFFICIAL = [
    # 15 with entities
    az_upper("[ORG: AZƏRBAYCAN RESPUBLİKASI SƏHİYYƏ NAZİRLİYİNİN] KOLLEGİYA QƏRARI"),
    az_upper("[ORG: ADA UNİVERSİTETİNİN] QƏBUL ŞÖBƏSİNİN ELANI"),
    az_upper("[LOC: LƏNKƏRAN ŞƏHƏRİNDƏ] SƏNAYE MƏHƏLLƏSİNİN YARADILMASI HAQQINDA"),
    az_upper("[ORG: DOST AGENTLİYİNİN] RƏHBƏRİ [PER: FƏRİD MƏMMƏDOVUN] HESABATI"),
    az_upper("[ORG: AZƏRBAYCAN DƏMİR YOLLARI QSC-NİN] SƏRNİŞİN DAŞIMA QAYDALARI"),
    az_upper("[LOC: QARABAĞ İQTİSADİ RAYONUNDA] BƏRPA İŞLƏRİNİN PLANLAŞDIRILMASI"),
    az_upper("[ORG: XALQ BANK ASC-NİN] SƏHMDARLARININ ÜMUMİ YIĞINCAĞI"),
    az_upper("[ORG: NATO-NUN] TƏHLÜKƏSİZLİK TƏLİMLƏRİ BARƏDƏ BİLDİRİŞ"),
    az_upper("[LOC: ARAZ ÇAYININ] SU EHTİYATLARINDAN İSTİFADƏ SAZİŞİ"),
    az_upper("[PER: ZAUR HƏSƏNOV] [ORG: EKOLOGİYA NAZİRLİYİNİN] İCLASINI AÇDI"),
    az_upper("[ORG: DÖVLƏT MİQRASİYA XİDMƏTİNİN] RƏSMİ MƏLUMATI"),
    az_upper("[LOC: QUBA RAYONUNDA] KƏND YOLLARININ ƏSASLI TƏMİRİ BARƏDƏ"),
    az_upper("[ORG: BAKI METROPOLİTENİ QSC-NİN] HƏRƏKƏT CƏDVƏLİNDƏ DƏYİŞİKLİK"),
    az_upper("[PER: KƏMALƏ İSMAYILOVA] [LOC: MİNGƏÇEVİRDƏ] KONFRANSA QATILDI"),
    az_upper("[ORG: VƏKİLLƏR KOLLEGİYASININ] İNTİZAM KOMİSSİYASININ RƏYİ"),
    # 10 entity-free headers
    az_upper("İXTİSAS SEÇİMİ VƏ MÜSABİQƏ ŞƏRTLƏRİ"),
    az_upper("SİFARİŞÇİNİN ÖHDƏLİKLƏRİ VƏ QƏBUL AKTI"),
    az_upper("İCAZƏLƏRİN VERİLMƏSİ VƏ LƏĞVİ MEXANİZMİ"),
    az_upper("DÖVLƏT RÜSUMLARI VƏ GÜZƏŞT DƏRƏCƏLƏRİ"),
    az_upper("NƏZARƏT TƏDBİRLƏRİ VƏ İNZİBATİ MƏSULİYYƏT"),
    az_upper("GİZLİLİK SİYASƏTİ VƏ ŞƏXSİ MƏLUMATLARIN QORUNMASI"),
    az_upper("TƏCHİZAT ZƏNCİRİ VƏ ANBAR UÇOTU QAYDASI"),
    az_upper("FÖVQƏLADƏ VƏZİYYƏT PLANI VƏ TƏXLİYƏ SXEMİ"),
    az_upper("KARGÜZARLIQ İŞLƏRİNİN TƏŞKİLİ VƏ QEYDİYYAT"),
    az_upper("İSTİFADƏÇİ RAZILAŞMASI VƏ LİSENZİYA ŞƏRTLƏRİ"),
]

TEST_HARD_NEGATIVES = [
    "Bölmə 8. Razılaşmanın şərtləri yalnız yazılı əlavə ilə dəyişdirilə bilər.",
    "Axşam «Xosrov və Şirin» əsərinin təhlilinə həsr olunmuş müzakirə keçirildi.",
    '"Dədə Qorqud" dastanı əsasında çəkilmiş bədii film yenidən bərpa olundu.',
    "Baharda Gənclər günü münasibətilə şəhər parklarında tədbirlər təşkil olunur.",
    "Yay Olimpiya Oyunları zamanı idmançılar yüksək nəticələr göstərdilər.",
    "Antik dövrdə Skitlər geniş çöllərdə köçəri həyat tərzi sürürdülər.",
    "Məktəbdə Fransız dili və Yapon dili dərnəkləri fəaliyyətə başladı.",
    "Hesabatda ÜDM artımı ilə yanaşı İKT ixracının həcmi də göstərilib.",
    "Rektor və dekan seçkiləri nizamnamədə nəzərdə tutulan qaydada aparılır.",
    'Oxucular «Qılınc və qələm» romanını böyük maraqla müzakirə etdilər.',
    "Qəsəbə mərkəzindəki Məscid binasının həyətində yaşıllıq zolağı salındı.",
    "Mühəndislər USB və GPS modullarının enerji sərfiyyatını sınaqdan keçirdilər.",
    "Tarix dərsində Midiyalılar tayfa birliyinin yaranma dövrü izah edildi.",
    "Tətbiqdə HTTP və SQL sorğularının sürəti optimallaşdırıldı.",
    'Televiziyada "Bəxt üzüyü" kinokomediyası bayram axşamı yayımlandı.',
    "Məqalədə Münəccimbaşı vəzifəsinin saraydakı rolu geniş şərh olunur.",
    "Arxeoloji qazıntılar zamanı İskitlər dövrünə aid saxsı qablar tapıldı.",
    "Qərarın Maddə 24 bəndində gömrük rüsumlarından azadolma qaydaları yazılıb.",
    "Direktor və müavin arasındakı səlahiyyət bölgüsü daxili əsasnamə ilə müəyyən olunur.",
    "Veb platforma HTML və CSS standartlarına uyğun yenidən dizayn edildi.",
    "Payızda Müəllimlər günü münasibətilə təhsil işçilərinə təşəkkürnamələr verildi.",
    'Konsertdə «Şur» muğamı gənc xanəndələr tərəfindən ifa olundu.',
    "General və polkovnik rütbələrinin verilməsi xüsusi sərəncamla həyata keçirilir.",
    "Layihədə Sİ alqoritmlərinin məlumat emalındakı dəqiqliyi yoxlanıldı.",
    "Fəsil II üzrə maliyyə yoxlamalarının nəticələri növbəti iclasda dinləniləcək.",
]


SPLIT_SPECS = {
    "val": {
        "news_official": VAL_NEWS_OFFICIAL,
        "informal_lowercase": VAL_INFORMAL_LOWERCASE,
        "allcaps_official": VAL_ALLCAPS_OFFICIAL,
        "hard_negatives": VAL_HARD_NEGATIVES,
    },
    "test": {
        "news_official": TEST_NEWS_OFFICIAL,
        "informal_lowercase": TEST_INFORMAL_LOWERCASE,
        "allcaps_official": TEST_ALLCAPS_OFFICIAL,
        "hard_negatives": TEST_HARD_NEGATIVES,
    },
}


def build_split_rows(split: str) -> list[dict]:
    rows: list[dict] = []
    for domain, items in SPLIT_SPECS[split].items():
        if len(items) != 25:
            raise ValueError(f"{split}/{domain} expected 25 items, got {len(items)}")
        for idx, markup in enumerate(items, start=1):
            text, tokens, tags = parse_annotated(markup)
            if domain == "informal_lowercase" and text != az_lower(text):
                raise ValueError(f"informal_lowercase not lowercase: {text!r}")
            if domain == "allcaps_official" and any(c.islower() for c in text):
                raise ValueError(f"allcaps_official has lowercase char: {text!r}")
            if domain == "hard_negatives" and any(t != "O" for t in tags):
                raise ValueError(f"hard_negatives has entity: {text!r}")
            rows.append(
                {
                    "id": f"{split}_{domain}_{idx:02d}",
                    "split": split,
                    "domain": domain,
                    "text": text,
                    "tokens": tokens,
                    "tags": tags,
                }
            )
    return rows


def verify_no_leakage(val_rows: list[dict], test_rows: list[dict]) -> None:
    val_sents = [(r["tokens"], r["tags"]) for r in val_rows]
    test_sents = [(r["tokens"], r["tags"]) for r in test_rows]

    if exact_overlap(val_sents, test_sents):
        raise ValueError("Exact overlap detected between val and test")
    if template_overlap(val_sents, test_sents):
        raise ValueError("Template overlap detected between val and test")
    if entity_overlap(val_sents, test_sents)["seen_exact"] != 0:
        raise ValueError("Entity overlap detected between val and test")

    for split_name, sents in (("val", val_sents), ("test", test_sents)):
        for i, s in enumerate(sents):
            others = sents[:i] + sents[i + 1 :]
            if exact_overlap([s], others):
                raise ValueError(f"Internal exact overlap in {split_name} at index {i}")
            if template_overlap([s], others):
                raise ValueError(f"Internal template overlap in {split_name} at index {i}")

    all_bench = val_sents + test_sents
    resplit_dir = ROOT / "data" / "resplit"
    for name in ("train_gold.conll", "val_gold.conll", "test_gold.conll"):
        p = resplit_dir / name
        if p.exists() and exact_overlap(all_bench, read_conll(p)):
            raise ValueError(f"Exact overlap with {p}")

    neg_dir = Path(os.environ.get("AZ_NEGATIVES_DIR", str(ROOT / "data" / "negatives")))
    for name in ("az_negatives_pool.jsonl", "az_negatives_validation.jsonl", "az_negatives_test.jsonl"):
        p = neg_dir / name
        if p.exists() and exact_overlap(all_bench, load_negatives(p)):
            raise ValueError(f"Exact overlap with {p}")


def write_benchmarks(out_dir: Path = BENCH_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    val_rows = build_split_rows("val")
    test_rows = build_split_rows("test")
    verify_no_leakage(val_rows, test_rows)

    manifest_files: dict[str, dict] = {}
    for split, rows in (("val", val_rows), ("test", test_rows)):
        fname = f"generalization_{split}.jsonl"
        fpath = out_dir / fname
        fpath.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )
        ent_counts = Counter(sp[0] for r in rows for sp in extract_spans(r["tags"]))
        manifest_files[fname] = {
            "sha256": sha256_file(fpath),
            "n_sents": len(rows),
            "domains": dict(Counter(r["domain"] for r in rows)),
            "entity_counts": dict(ent_counts),
        }

    manifest = {"files": manifest_files}
    (out_dir / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


if __name__ == "__main__":
    manifest = write_benchmarks()
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
