"""Write Indonesian sentences with Sahabat-AI (vLLM), by category with fixed mix ratios. Usage: N SEED OUT."""

import json
import random
import re
import sys

from vllm import LLM, SamplingParams

MODEL = "GoToCompany/gemma2-9b-cpt-sahabatai-v1-instruct"
PER_REQUEST = 20

CATEGORIES = {
    "santai": (
        0.20,
        [
            "obrolan santai antar teman",
            "chat WhatsApp keluarga",
            "ngobrol dengan tetangga",
            "keluarga di rumah: orang tua, anak, kakak, adik",
            "masak dan makan di rumah",
            "cerita pengalaman kemarin",
            "rencana akhir pekan",
            "hobi dan olahraga",
            "hewan peliharaan",
            "cuaca dan hujan",
            "pacaran dan pertemanan",
            "anak kos dan kontrakan",
        ],
    ),
    "gaul": (
        0.15,
        [
            "obrolan anak muda Jakarta pakai gue/lo dan bahasa gaul",
            "main game online bareng teman (mabar, rank, nge-lag)",
            "nongkrong di kafe",
            "ekspresi kaget, kesal, senang, bingung (anjir, waduh, ya ampun, lho)",
            "curhat ke sahabat",
            "gosip selebriti dan drama",
            "nonton konser dan festival musik",
            "anak kuliahan yang malas dan telat",
        ],
    ),
    "campur_inggris": (
        0.15,
        [
            "rapat kantor dengan istilah bahasa Inggris (meeting, deadline, follow up)",
            "kerja di startup teknologi (deploy, bug, review, update)",
            "media sosial (viral, story, healing, vibes)",
            "marketing dan jualan online (endorse, engagement, campaign)",
            "kerja remote dan WFH",
            "belajar coding dan karier di IT",
            "skincare dan fashion",
            "investasi dan crypto",
        ],
    ),
    # Target is 15% after filtering; the filter drops ~40% of these for having no number.
    "angka": (
        0.25,
        [
            "harga barang dan uang (Rp, ribu, juta, persen)",
            "tanggal, jam, dan jadwal (WIB, tanggal, tahun)",
            "nomor telepon, alamat, nomor rumah",
            "ukuran dan jarak (km, kg, cm, liter, derajat)",
            "singkatan umum di Indonesia (KTP, SIM, BPJS, STNK, DPR, OTW)",
            "skor pertandingan sepak bola dan badminton",
            "data statistik dan laporan keuangan",
            "resep masakan dengan takaran",
            "tahun dan peristiwa sejarah Indonesia",
        ],
    ),
    "formal": (
        0.20,
        [
            "berita politik dan pemerintahan",
            "berita ekonomi dan bisnis",
            "prakiraan cuaca dan bencana alam",
            "pengumuman di stasiun, bandara, atau pelabuhan",
            "layanan pelanggan yang sopan",
            "kalimat ilmiah atau akademis",
            "pidato resmi dan sambutan acara",
            "petunjuk penggunaan dan instruksi",
            "kesehatan: ke dokter, apotek, rumah sakit",
            "pendidikan: sekolah, ujian, beasiswa",
            "sejarah dan budaya Indonesia",
            "surat resmi dan email kantor",
        ],
    ),
    "khas_indonesia": (
        0.10,
        [
            "kalimat dengan kata khas Indonesia yang berbeda dari bahasa Melayu (mobil, kantor, uang, apotek, sepeda motor)",
            "transportasi: ojol, KRL, TransJakarta, angkot, macet",
            "belanja di pasar, warung, dan minimarket",
            "liburan dan kuliner daerah di Indonesia",
            "urusan di kantor kelurahan, bank, dan kantor pos",
        ],
    ),
    "tanya": (
        0.05,
        [
            "pertanyaan menanyakan arah dan tempat",
            "pertanyaan ke penjual soal harga dan barang",
            "pertanyaan ke teman soal rencana dan kabar",
            "pertanyaan ke guru atau dosen",
        ],
    ),
}

# Without these, the speaker and place pull the model off the category.
RULES = {
    "angka": "- Setiap kalimat wajib memuat angka yang ditulis dengan digit (harga, jam, tanggal, jumlah, ukuran, skor) atau singkatan huruf besar.\n",
    "campur_inggris": "- Setiap kalimat wajib memuat paling sedikit satu kata atau istilah bahasa Inggris.\n",
    "gaul": "- Pakai bahasa gaul sehari-hari (gue, lo, nggak, banget, dong, sih).\n",
}

# Random speaker and place per request, so requests on the same topic differ.
SPEAKERS = [
    "ibu rumah tangga",
    "mahasiswa",
    "pegawai kantoran",
    "sopir ojol",
    "pedagang pasar",
    "guru SD",
    "dokter",
    "remaja SMA",
    "pensiunan",
    "karyawan bank",
    "petani",
    "programmer",
    "penyiar radio",
    "satpam",
    "perawat",
    "wartawan",
    "pemilik warung",
    "anak kecil",
    "pejabat daerah",
    "youtuber",
]
PLACES = [
    "Jakarta",
    "Bandung",
    "Surabaya",
    "Medan",
    "Makassar",
    "Yogyakarta",
    "Semarang",
    "Palembang",
    "Denpasar",
    "Balikpapan",
    "Malang",
    "Pontianak",
    "Manado",
    "Padang",
    "Banjarmasin",
    "Bekasi",
]

PROMPT = """Tuliskan {n} kalimat bahasa Indonesia yang natural untuk dibacakan oleh pengisi suara.
Topik: {topic}.
Pembicara: {speaker}, tinggal di {place}.
Aturan:
- Satu kalimat per baris, diberi nomor 1 sampai {n}.
- Panjang 5 sampai 25 kata. Variasikan panjangnya: sebagian pendek, banyak yang sedang, sebagian panjang.
- Setiap kalimat harus masuk akal dan lengkap, seperti diucapkan orang dalam situasi nyata.
- Setiap kalimat berbeda isi dan susunan katanya, jangan mengulang pola yang sama.
- Pakai nama orang, tempat, dan benda yang beragam.
- Tulis seperti orang Indonesia sungguhan bicara, bukan bahasa Melayu.
- Jangan pakai garis miring (/), tanda kurung, atau emoji.
{rule}- Jangan tambahkan penjelasan apa pun.

Contoh gaya yang diinginkan (topik lain):
1. Gue udah nunggu di depan stasiun dari jam tujuh, tapi lo belum muncul juga, masih di mana sih?
2. Mohon maaf, karena ada perbaikan jalur, kereta tujuan Bogor akan terlambat sekitar lima belas menit."""


def main():
    total, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    rng = random.Random(seed)
    jobs = []
    for cat, (share, topics) in CATEGORIES.items():
        for i in range(max(1, round(total * share / PER_REQUEST))):
            jobs.append((cat, topics[i % len(topics)], rng.choice(SPEAKERS), rng.choice(PLACES)))
    rng.shuffle(jobs)

    llm = LLM(MODEL, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.92)
    msgs = [
        [
            {
                "role": "user",
                "content": PROMPT.format(n=PER_REQUEST, topic=t, speaker=sp, place=pl, rule=RULES.get(c, "")),
            }
        ]
        for c, t, sp, pl in jobs
    ]
    params = [
        SamplingParams(temperature=1.0, top_p=0.95, max_tokens=1500, seed=seed * 100_000 + i) for i in range(len(jobs))
    ]
    outs = llm.chat(msgs, params)

    with open(out, "w") as f:
        for (cat, topic, _, _), o in zip(jobs, outs):
            f.writelines(
                json.dumps({"text": s, "category": cat, "topic": topic}, ensure_ascii=False) + "\n"
                for s in re.findall(r"^\s*\d+[.)]\s*(.+?)\s*$", o.outputs[0].text, re.MULTILINE)
            )


if __name__ == "__main__":
    main()
