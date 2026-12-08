"""Pair-aware clean-room RAG hallucination dataset synthesis with exact char spans & anti-shortcut controls."""

from __future__ import annotations

import random
import re
from typing import Any

from .domains_citizen import CITIZEN_CLUSTERS
from .domains_public import PUBLIC_CLUSTERS

ALL_CLUSTERS: list[dict[str, Any]] = PUBLIC_CLUSTERS + CITIZEN_CLUSTERS

DOMAIN_SECTION_PROSE: dict[str, dict[str, list[str]]] = {
    "bpjs_kesehatan_jkn": {
        "p1": [
            "Penyelenggaraan Program Jaminan Kesehatan Nasional dilaksanakan berlandaskan prinsip gotong royong, nirlaba, keterbukaan, kehati-hatian, akuntabilitas, serta portabilitas manfaat di seluruh wilayah Indonesia. Setiap peserta yang iurannya berstatus aktif berhak menerima pelayanan kesehatan dasar hingga rujukan spesialistik sesuai indikasi klinis tanpa membeda-bedakan segmen kepesertaan.",
            "Dalam mekanisme kendali mutu serta kendali biaya layanan kesehatan nasional, pembayaran klaim fasilitas tingkat pertama menggunakan skema kapitasi berbasis jumlah peserta terdaftar, sedangkan rumah sakit mitra rujukan menerapkan paket tarif Indonesian Case-Based Groups (INA-CBGs) beserta standar obat Formularium Nasional.",
            "Validasi identitas layanan dapat memakai Kartu Indonesia Sehat fisik, Nomor Induk Kependudukan pada e-KTP, maupun kartu digital di aplikasi resmi pada loket pendaftaran maupun anjungan mandiri rumah sakit.",
        ],
        "p2": [
            "Prosedur administrasi rumah sakit mewajibkan petugas Pelayanan Informasi dan Pengaduan Peserta (PIPP) memberikan penjelasan tertulis apabila terdapat kendala penjaminan, kelengkapan berkas surat rujukan berjenjang, atau validasi kontrol poliklinik spesialis tanpa pungutan tambahan di luar ketentuan resmi.",
            "Untuk peserta segmen pekerja penerima upah, keteraturan pemotongan dan penyetoran iuran menjadi tanggung jawab pemberi kerja, sementara peserta mandiri wajib menjaga kelancaran autodebet bulanan guna mencegah status nonaktif sementara.",
        ],
    },
    "pajak_coretax_umkm": {
        "p1": [
            "Modernisasi administrasi perpajakan Indonesia menganut asas self-assessment yang didukung infrastruktur sistem inti administrasi perpajakan terpadu (Coretax) guna menyatukan pengelolaan buku besar wajib pajak, faktur elektronik, bukti potong unifikasi, dan pencatatan kode billing.",
            "Identitas tunggal wajib pajak orang pribadi penduduk kini diselaraskan dengan Nomor Induk Kependudukan enam belas digit sehingga pencocokan profil keluarga, daftar harta kekayaan, serta kredit pemotongan pajak pihak ketiga berjalan lebih tertib.",
            "Wajib pajak wajib menyimpan arsip pembukuan, catatan peredaran bruto bulanan, rekening koran transaksi usaha, serta nomor transaksi penerimaan negara sekurang-kurangnya sepuluh tahun guna memudahkan klarifikasi apabila menerima surat imbauan KPP.",
        ],
        "p2": [
            "Apabila wajib pajak menemui kekeliruan pengisian pada SPT yang sudah disampaikan maupun kesalahan kode jenis setoran billing, sistem menyediakan mekanisme pembetulan elektronik dan pemindahbukuan daring tanpa perlu mencari perantara tidak resmi.",
            "Seluruh komunikasi imbauan pemeriksaan resmi selalu mencantumkan tanda tangan elektronik pejabat berwenang dan dikirimkan melalui portal wajib pajak resmi, bukan melalui pesan pribadi yang meminta pengisian file aplikasi berbahaya.",
        ],
    },
    "dukcapil_pertanahan_bpn": {
        "p1": [
            "Tata kelola administrasi kependudukan nasional menargetkan terwujudnya satu data kependudukan akurat mencakup Kartu Tanda Penduduk elektronik, Kartu Keluarga, Akta Kelahiran, hingga Akta Pencatatan Sipil lainnya dengan dokumen bertanda tangan elektronik QR yang sah tanpa kewajiban legalisir stempel basah.",
            "Di sektor pertanahan dan tata ruang, Kementerian Agraria dan Tata Ruang/Badan Pertanahan Nasional menyelenggarakan pendaftaran tanah, pengukuran bidang spasial, pemeliharaan peralihan hak jual beli atau waris, penghapusan hak tanggungan, hingga konversi menuju Sertipikat Elektronik.",
            "Masyarakat didorong mengakses aplikasi resmi Identitas Kependudukan Digital serta Sentuh Tanahku secara langsung di loket pelayanan terpadu agar terhindar dari pungutan perantara tidak resmi.",
        ],
        "p2": [
            "Setiap pengajuan pembaruan data keluarga ataupun pemeliharaan warkah sertipikat mensyaratkan dokumen sumber yang sah dan asli guna menjaga keamanan hukum keperdataan maupun kebendaan properti.",
            "Perubahan teknis oleh petugas maupun pemecahan bidang mandiri memiliki standar jangka layanan terukur dan tarif PNBP transparan yang diumumkan terbuka pada papan informasi kantor maupun portal instansi.",
        ],
    },
    "pendidikan_beasiswa_kampus": {
        "p1": [
            "Ekosistem pendidikan tinggi, vokasi, serta dasar-menengah nasional dijalankan berlandaskan Standar Nasional Pendidikan guna membuka akses kuliah adil tanpa hambatan ekonomi melalui bantuan PIP, KIP Kuliah Merdeka, Beasiswa Pendidikan Indonesia, dan LPDP.",
            "Integrasi data peserta didik, mahasiswa, dosen, serta akreditasi program studi dipantau terpusat melalui Dapodik, PDDIKTI, serta sistem Penomoran Ijazah Nasional agar keabsahan kualifikasi lulusan mudah diverifikasi institusi maupun pengguna lulusan.",
            "Perguruan tinggi berkewajiban menyelenggarakan peninjauan golongan biaya pendidikan berbasis kondisi ekonomi riil orang tua serta melindungi hak peserta didik dari kekerasan maupun penahanan dokumen kelulusan.",
        ],
        "p2": [
            "Penerima bantuan pendidikan dan beasiswa wajib mematuhi kontrak pencapaian akademik berkala, pelaporan aktivitas studi, serta komitmen kontribusi kembali sesuai ketentuan pengelola program beasiswa masing-masing.",
            "Setiap kendala administratif seperti kebutuhan penundaan studi karena sakit keras atau sinkronisasi data pangkalan data harus ditempuh lewat saluran biro akademik dan portal resmi instansi terkait.",
        ],
    },
    "perbankan_qris_ojk_syariah": {
        "p1": [
            "Stabilitas sektor keuangan ritel dan perlindungan konsumen perbankan serta penyelenggara jasa pembayaran diatur terpadu oleh Bank Indonesia bersama Otoritas Jasa Keuangan guna memastikan keandalan sistem pembayaran QRIS, BI-FAST, maupun transparansi produk pembiayaan.",
            "Setiap penyedia layanan perbankan konvensional maupun syariah wajib menyampaikan ringkasan informasi produk secara utuh mencakup rincian akad, suku bunga atau margin, biaya penutupan, hingga mekanisme restrukturisasi saat debitur mengalami kesulitan likuiditas sah.",
            "Pengawasan integritas keuangan turut membatasi tata cara penagihan kredit konsumen dan mewajibkan pelaporan transaksi tunai bernilai besar serta pemutakhiran data kolektibilitas kredit pada SLIK.",
        ],
        "p2": [
            "Nasabah perbankan ritel dilindungi oleh mekanisme penjaminan simpanan selama memenuhi kriteria kelayakan serta memiliki hak sanggah atas transaksi non-OTP bermasalah atau kesalahan debet QRIS gagal di mesin merchant.",
            "Di sisi lain, pemegang rekening wajib menjaga kerahasiaan PIN, kata sandi, dan OTP serta tidak memasang berkas aplikasi tidak dikenal dari pengirim yang mengaku pegawai instansi keuangan.",
        ],
    },
    "ketenagakerjaan_pesangon_jht": {
        "p1": [
            "Hubungan industrial ketenagakerjaan di Indonesia diatur untuk menyeimbangkan perlindungan hak dasar pekerja serta kepastian iklim usaha melalui pengaturan PKWT, PKWTT, batas jam kerja lembur, pengupahan minimum, dan pemutusan hubungan kerja sesuai PP Nomor 35 Tahun 2021.",
            "Pemberi kerja berkewajiban mendaftarkan seluruh tenaga kerja ke dalam program jaminan sosial BPJS Ketenagakerjaan meliputi JKK, JKM, JHT, Jaminan Pensiun, dan Jaminan Kehilangan Pekerjaan beserta penyetoran iuran bulanan secara tertib.",
            "Jika muncul perselisihan mengenai upah, kompensasi kontrak, atau pesangon PHK, pekerja dan pengusaha wajib terlebih dahulu menempuh musyawarah perundingan bipartit tertulis sebelum mencatatkannya ke Dinas Ketenagakerjaan setempat.",
        ],
        "p2": [
            "Kepastian masa percobaan, pemberian surat pengalaman kerja asli, perlindungan pekerja perempuan selama hamil dan melahirkan, serta pembayaran THR keagamaan tepat waktu menjadi bagian penting kepatuhan normatif perusahaan.",
            "Dokumentasi slip gaji rinci, kontrak kerja bertanda tangan kedua pihak, serta pengecekan berkala saldo iuran di aplikasi JMO membantu pekerja menjaga hak jaminan sosialnya.",
        ],
    },
    "kesehatan_primer_kia": {
        "p1": [
            "Transformasi layanan kesehatan primer Kementerian Kesehatan memfokuskan upaya pencegahan penyakit menular, penurunan angka stunting balita, pengendalian penyakit tidak menular kronis, dan penanganan cepat kegawatdaruratan dari tingkat Posyandu hingga Puskesmas serta rumah sakit.",
            "Masyarakat diedukasi untuk menerapkan pengobatan rasional berdasarkan rekomendasi tenaga medis terlatih serta mengikuti standar batas penggunaan obat setelah kemasan dibuka (BUD) guna mencegah risiko toksisitas maupun resistansi obat.",
            "Buku Kesehatan Ibu dan Anak (KIA), imunisasi dasar lengkap sejak baru lahir, konsumsi Tablet Tambah Darah, serta pencatatan di platform kesehatan terintegrasi mendukung keselamatan pasien sepanjang siklus hidup.",
        ],
        "p2": [
            "Pengenalan gejala gawat darurat akut seperti ciri stroke SeGeRa Ke RS, tanda bahaya kebocoran plasma demam berdarah, maupun pertolongan pertama gigitan hewan penular rabies menentukan keberhasilan penyelamatan pasien di masa kritis.",
            "Keluarga disarankan menghindari mitos pengobatan berbahaya dan menggunakan kanal resmi BPOM maupun puskesmas untuk memastikan keamanan produk pangan maupun obat rumah tangga.",
        ],
    },
    "perlindungan_konsumen_niaga": {
        "p1": [
            "Undang-Undang Nomor 8 Tahun 1999 tentang Perlindungan Konsumen bersama ketentuan perdagangan elektronik, pengawasan metrologi legal, sertifikasi halal BPJPH, perizinan berusaha OSS RBA, serta UU Pelindungan Data Pribadi menjamin transaksi niaga yang adil dan transparan.",
            "Pelaku usaha mikro hingga korporasi diwajibkan memberikan keterangan mutu barang dan jasa secara jujur, tidak mengalihkan kerugian cacat pabrik lewat klausula baku sepihak, serta menunaikan kewajiban garansi atau kompensasi pelanggaran SLA.",
            "Pengamanan hak kekayaan intelektual seperti pendaftaran merek dagang serta kepatuhan keamanan pangan dan kosmetik membantu mencegah pembajakan merek maupun peredaran iklan menyesatkan di marketplace digital.",
        ],
        "p2": [
            "Konsumen yang menghadapi pengiriman bermasalah, paket COD fiktif, atau keterlambatan serah terima hunian disarankan menyimpan bukti tangkapan layar transaksi, nomor tiket gangguan, resi, hingga video pembukaan kemasan sebagai bahan resolusi.",
            "Badan Penyelesaian Sengketa Konsumen (BPSK) maupun instansi pengawas sektoral menyediakan jalur mediasi gratis guna menyeimbangkan posisi konsumen dan pelaku usaha secara berkeadilan.",
        ],
    },
}

_CTX_OPENERS = [
    "Ringkasan Panduan Operasional {domain_lbl} [{doc_code}] — {title}:",
    "Dokumen Referensi Layanan Publik [{doc_code}] ({domain_lbl}) perihal {title}:",
    "Pedoman Rujukan Resmi Unit Layanan ({doc_code}) tentang {title}:",
    "Ikhtisar Ketentuan Teknis [{doc_code}] — Topik {title}:",
]

_QUERY_PREFIXES = [
    "",
    "Mohon informasi resminya, ",
    "Izin bertanya admin, ",
    "Tolong jelaskan singkat, ",
    "Mau memastikan aturan sesuai SOP: ",
]

_ANS_PREFIXES = [
    "Berdasarkan dokumen rujukan, ",
    "Mengacu ketentuan resmi pada konteks di atas, ",
    "Sesuai panduan operasional tersebut, ",
    "Merujuk informasi pada dokumen layanan, ",
    "",
]

_SFT_SYSTEM_PROMPT = (
    "Anda adalah auditor verifikasi faktual (NusaVerif Judge) untuk sistem RAG bahasa Indonesia. "
    "Periksa apakah setiap klaim di Jawaban Diduga benar-benar didukung oleh Konteks Rujukan. "
    "Balas HANYA menggunakan satu objek JSON valid tanpa teks pengantar maupun blok markdown."
)


def _cap_first(text: str) -> str:
    if not text:
        return text
    return text[0].upper() + text[1:]


def _build_context(
    cluster: dict[str, Any],
    v: dict[str, str],
    rng: random.Random,
    is_long_context: bool,
    doc_serial: int,
) -> tuple[str, str]:
    domain = str(cluster["domain"])
    doc_code = f"DOC-NV-{doc_serial:04d}"
    opener = rng.choice(_CTX_OPENERS).format(
        domain_lbl=domain.replace("_", " ").title(),
        doc_code=doc_code,
        title=cluster["title"],
    )
    core_body = cluster["ctx_tpl"].format(**v)
    extra = cluster["extra_ctx"]
    tail_note = f"Referensi unit layanan tercatat pada berkas arsip {doc_code} ({domain})."
    core_section = f"{core_body} {extra} {tail_note}"

    if not is_long_context:
        context = f"{opener} {core_section}"
        return context, doc_code

    prose = DOMAIN_SECTION_PROSE[domain]
    other_domains = [d for d in DOMAIN_SECTION_PROSE if d != domain]
    d2 = rng.choice(other_domains)
    d3 = rng.choice([d for d in other_domains if d != d2])

    p1_list = list(prose["p1"])
    p2_list = list(prose["p2"])
    rng.shuffle(p1_list)
    rng.shuffle(p2_list)

    sec1 = " ".join(p1_list) + " " + DOMAIN_SECTION_PROSE[d2]["p1"][rng.randrange(len(DOMAIN_SECTION_PROSE[d2]["p1"]))]
    sec2 = " ".join(p2_list) + " " + " ".join(DOMAIN_SECTION_PROSE[d3]["p1"][:2]) + " " + DOMAIN_SECTION_PROSE[d2]["p2"][0]

    # Repeat clean regulatory prose elaboration so Bagian III starts strictly past word index 640 (> 512 tokens)
    word_check = f"{opener}\n\nBagian I - Kerangka Tata Kelola Umum\n{sec1}\n\nBagian II - Prosedur Pengawasan & Administrasi\n{sec2}"
    filler_pool = [
        DOMAIN_SECTION_PROSE[domain]["p1"][0],
        DOMAIN_SECTION_PROSE[d2]["p1"][1],
        DOMAIN_SECTION_PROSE[d3]["p2"][0],
        DOMAIN_SECTION_PROSE[domain]["p2"][0],
    ]
    f_idx = 0
    while len(word_check.split()) < 740:
        word_check += " " + filler_pool[f_idx % len(filler_pool)]
        f_idx += 1

    long_ctx = (
        f"{word_check}\n\n"
        f"Bagian III - Ketentuan Khusus {cluster['title']} ({doc_code})\n"
        f"{core_section}"
    )
    return long_ctx, doc_code


def _render_question(cluster: dict[str, Any], rng: random.Random, uid: int) -> str:
    q_base = str(rng.choice(cluster["questions"]))
    pfx = rng.choice(_QUERY_PREFIXES)
    # Append lightweight disambiguating tag in minor cases or keep natural question variation
    if pfx:
        q_out = f"{pfx}{q_base[0].lower()}{q_base[1:]}" if len(q_base) > 1 and not q_base[:2].isupper() else f"{pfx}{q_base}"
    else:
        q_out = q_base
    return q_out.strip()


def _compose_faithful_answer(cluster: dict[str, Any], v: dict[str, str], rng: random.Random, doc_code: str) -> str:
    c0 = rng.choice(cluster["clauses"][0]).format(**v)
    c1 = rng.choice(cluster["clauses"][1]).format(**v)
    c2 = rng.choice(cluster["clauses"][2]).format(**v)
    pfx = rng.choice(_ANS_PREFIXES)
    if pfx:
        c0_fmt = f"{pfx}{c0[0].lower()}{c0[1:]}" if len(c0) > 1 else f"{pfx}{c0}"
    else:
        c0_fmt = c0
    order_mode = rng.random()
    if order_mode < 0.72:
        ans = f"{c0_fmt} {c1} {c2}"
    else:
        # Reverse c1/c2 order for harder syntactic variance
        ans = f"{c0_fmt} {c2} {c1}"
    if rng.random() < 0.35:
        ans = f"{ans} (Acuan: {doc_code})."
    return ans.strip()


def _apply_single_corruption(
    parts: list[str],
    corr_type: str,
    corr_spec: dict[str, Any],
    v: dict[str, str],
    rng: random.Random,
) -> tuple[list[str], int, str, str]:
    c_idx = int(corr_spec["clause_idx"])
    frag = str(corr_spec["text"]).format(**v).strip()
    reason = str(corr_spec["reason"]).format(**v).strip()

    if corr_type in {"negation_inversion"}:
        # Standalone contradictory sentence replacing clause c_idx
        bad_sent = _cap_first(frag)
        if not bad_sent.endswith((".", "!", "?")):
            bad_sent += "."
        parts[c_idx] = bad_sent
        span_text = bad_sent[:-1] if bad_sent.endswith(".") and not frag.endswith(".") else bad_sent
        return parts, c_idx, span_text, reason

    if corr_type in {"numeric_distortion", "temporal_error"}:
        wrappers = [
            f"Secara rinci, {frag}.",
            f"Dalam pelaksanaannya, {frag}.",
            f"Ketentuan resminya menyebutkan bahwa {frag}.",
        ]
        wrap = rng.choice(wrappers)
        parts[c_idx] = wrap
        return parts, c_idx, frag, reason

    if corr_type == "entity_swap":
        wrappers = [
            f"Pengajuan maupun penetapan hal tersebut ditangani {frag}.",
            f"Pelaksanaan administrasinya berpedoman pada {frag}.",
        ]
        wrap = rng.choice(wrappers)
        parts[c_idx] = wrap
        return parts, c_idx, frag, reason

    if corr_type == "legal_citation_fabrication":
        # Replace filler/extra part or attach seamlessly at c_idx while flagging only the fabricated citation span
        base = parts[c_idx].rstrip(".")
        joiner = rng.choice([", ", " — "])
        parts[c_idx] = f"{base}{joiner}{frag}."
        return parts, c_idx, frag, reason

    # unsupported_extrinsic
    base = parts[c_idx].rstrip(".")
    connector = rng.choice([", ", "; bahkan ", " serta "])
    if frag.startswith(("dengan ", "serta ", "ditambah ", "disertai ", "wajib ")):
        parts[c_idx] = f"{base}, {frag}."
    else:
        parts[c_idx] = f"{base}{connector}{frag}."
    return parts, c_idx, frag, reason


def _compose_hallucinated_answer(
    cluster: dict[str, Any],
    v: dict[str, str],
    rng: random.Random,
    subtypes: list[str],
    doc_code: str,
) -> tuple[str, list[dict[str, Any]]]:
    parts = [
        rng.choice(cluster["clauses"][0]).format(**v),
        rng.choice(cluster["clauses"][1]).format(**v),
        rng.choice(cluster["clauses"][2]).format(**v),
    ]
    pfx = rng.choice(_ANS_PREFIXES)
    if pfx and len(parts[0]) > 1:
        parts[0] = f"{pfx}{parts[0][0].lower()}{parts[0][1:]}"

    chosen_targets: list[tuple[int, str, str, str]] = []
    used_indices: set[int] = set()
    for st in subtypes:
        spec = dict(cluster["corruptions"][st])
        c_idx = int(spec["clause_idx"])
        # Avoid colliding two corruptions in the exact same clause index if multi-span
        if c_idx in used_indices:
            avail = [i for i in range(3) if i not in used_indices]
            if not avail:
                continue
            spec["clause_idx"] = avail[0]
        parts, final_idx, span_text, reason = _apply_single_corruption(parts, st, spec, v, rng)
        used_indices.add(final_idx)
        chosen_targets.append((final_idx, st, span_text, reason))

    answer = " ".join(parts)
    if rng.random() < 0.25:
        answer = f"{answer} ({doc_code})."

    spans: list[dict[str, Any]] = []
    search_cursor = 0
    for _, st, span_text, reason in sorted(chosen_targets, key=lambda x: answer.find(x[2])):
        pos = answer.find(span_text, search_cursor)
        if pos < 0:
            pos = answer.find(span_text)
        assert pos >= 0, f"Span '{span_text}' not found in '{answer}'"
        end = pos + len(span_text)
        assert answer[pos:end] == span_text
        spans.append({
            "start": pos,
            "end": end,
            "text": span_text,
            "error_type": st,
            "explanation": reason,
        })
        search_cursor = end

    # Sort spans by start offset and verify strictly non-overlapping
    spans.sort(key=lambda sp: sp["start"])
    for i in range(1, len(spans)):
        assert spans[i]["start"] >= spans[i - 1]["end"], f"Overlapping spans in {cluster['cluster_id']}: {spans}"
    return answer, spans


def _verdict_for(subtypes: list[str], is_hallucinated: bool) -> str:
    if not is_hallucinated:
        return "faithful"
    primary = subtypes[0]
    if primary in {"numeric_distortion", "temporal_error"}:
        return "numeric_or_temporal_hallucination"
    if primary in {"negation_inversion", "entity_swap"}:
        return "contradiction_negation"
    return "unsupported_fabrication"


def generate_split_rows(
    clusters: list[dict[str, Any]],
    count: int,
    split_name: str,
    seed: int,
    long_ratio: float,
    allowed_subtypes: list[str],
    multi_span_ratio: float = 0.20,
    serial_offset: int = 1000,
) -> list[dict[str, Any]]:
    """Generate balanced faithful + span-labeled hallucinated rows strictly from provided clusters."""
    rng = random.Random(seed)
    subtypes_all = ["numeric_distortion", "temporal_error", "legal_citation_fabrication", "negation_inversion", "entity_swap", "unsupported_extrinsic"]
    rows: list[dict[str, Any]] = []
    seen_ctx: set[str] = set()
    seen_ans: set[str] = set()

    for i in range(count):
        cluster = clusters[i % len(clusters)]
        v_idx = (i // len(clusters) + rng.randrange(len(cluster["variants"]))) % len(cluster["variants"])
        variant = cluster["variants"][v_idx]
        is_long = rng.random() < long_ratio
        is_hal = (i % 2 == 1)

        # Pick unique doc_serial for context uniqueness
        serial = serial_offset + i
        for attempt in range(20):
            context, doc_code = _build_context(cluster, variant, rng, is_long_context=is_long, doc_serial=serial + attempt * 50000)
            question = _render_question(cluster, rng, i)
            if is_hal:
                st1 = allowed_subtypes[(i // 2 + attempt) % len(allowed_subtypes)]
                chosen_sts = [st1]
                if rng.random() < multi_span_ratio:
                    cand_second = [s for s in allowed_subtypes if s != st1]
                    if cand_second:
                        st2 = rng.choice(cand_second)
                        chosen_sts.append(st2)
                answer, spans = _compose_hallucinated_answer(cluster, variant, rng, chosen_sts, doc_code)
                verdict = _verdict_for(chosen_sts, True)
                faith_score = 0.2 if len(spans) > 1 or verdict == "contradiction_negation" else 0.5
                gold_faithful_ref = _compose_faithful_answer(cluster, variant, rng, doc_code)
            else:
                answer = _compose_faithful_answer(cluster, variant, rng, doc_code)
                spans = []
                verdict = "faithful"
                faith_score = 1.0
                gold_faithful_ref = answer

            norm_c = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", context.lower())).strip()
            norm_a = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", answer.lower())).strip()
            if norm_c not in seen_ctx and norm_a not in seen_ans:
                seen_ctx.add(norm_c)
                seen_ans.add(norm_a)
                break

        words = context.split()
        ev_after_512 = bool(is_long and len(words) >= 640)
        rows.append({
            "id": f"nv_{split_name}_{i + 1:05d}",
            "split": split_name,
            "domain": cluster["domain"],
            "cluster_id": cluster["cluster_id"],
            "question": question,
            "context": context,
            "answer": answer,
            "is_hallucinated": is_hal,
            "verdict": verdict,
            "faithfulness_score": faith_score,
            "primary_error_type": spans[0]["error_type"] if spans else "none",
            "hallucinated_spans": spans,
            "is_long_context": is_long,
            "evidence_after_token_512": ev_after_512,
            "context_word_count": len(words),
            "_gold_corrected_answer": gold_faithful_ref,
        })
    rng.shuffle(rows)
    return rows


def format_sft_example(row: dict[str, Any]) -> dict[str, Any]:
    """Convert a span-labeled verification row into Stage-2 Qwen3-4B JSON-judge chat-SFT format."""
    target = {
        "verdict": row["verdict"],
        "faithfulness_score": float(row["faithfulness_score"]),
        "hallucinated_spans": [
            {
                "text": sp["text"],
                "error_type": sp["error_type"],
                "reason": sp["explanation"],
            }
            for sp in row["hallucinated_spans"]
        ],
        "corrected_answer": row.get("_gold_corrected_answer", row["answer"]),
    }
    user_msg = (
        f"### Konteks Rujukan:\n{row['context']}\n\n"
        f"### Pertanyaan Warga:\n{row['question']}\n\n"
        f"### Jawaban Diduga:\n{row['answer']}\n\n"
        "Evaluasi kesetiaan faktual Jawaban Diduga hanya berdasarkan Konteks Rujukan di atas dan "
        'kembalikan JSON berformat {"verdict": ..., "faithfulness_score": ..., "hallucinated_spans": [...], "corrected_answer": ...}.'
    )
    return {
        "id": row["id"],
        "source_split": row["split"],
        "domain": row["domain"],
        "cluster_id": row["cluster_id"],
        "is_hallucinated": bool(row["is_hallucinated"]),
        "verdict": row["verdict"],
        "primary_error_type": row["primary_error_type"],
        "is_long_context": bool(row["is_long_context"]),
        "hallucinated_spans_ref": [
            {"text": sp["text"], "error_type": sp["error_type"]} for sp in row["hallucinated_spans"]
        ],
        "messages": [
            {"role": "system", "content": _SFT_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": __import__("json").dumps(target, ensure_ascii=False)},
        ],
    }


def summarize_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    faithful = [r for r in rows if not r["is_hallucinated"]]
    halluc = [r for r in rows if r["is_hallucinated"]]
    mean_f = sum(len(r["answer"].split()) for r in faithful) / max(1, len(faithful))
    mean_h = sum(len(r["answer"].split()) for r in halluc) / max(1, len(halluc))
    ratio = abs(mean_f - mean_h) / max(1e-9, mean_f)
    return {
        "total": len(rows),
        "faithful": len(faithful),
        "hallucinated": len(halluc),
        "long_context_count": sum(1 for r in rows if r["is_long_context"]),
        "mean_words_faithful_ans": round(mean_f, 2),
        "mean_words_halluc_ans": round(mean_h, 2),
        "length_parity_delta": round(ratio, 4),
    }
