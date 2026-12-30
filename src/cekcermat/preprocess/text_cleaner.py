import re
import string
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# Inisialisasi stopword Sastrawi
factory = StopWordRemoverFactory()
sastrawi_stopwords = set(factory.get_stop_words())

# Daftar stopword tambahan umum untuk berita bahasa Indonesia
additional_stopwords = {
    'detik', 'kompas', 'cnn', 'tempo', 'republika', 'antara', 'liputan6',
    'id', 'com', 'co', 'www', 'https', 'http', 'html', 'dikutip', 'dilansir',
    'baca', 'juga', 'halaman', 'berikut', 'artikel', 'foto', 'video', 'redaksi',
    'editor', 'penulis', 'reporter', 'update', 'berita', 'simak'
}
ALL_STOPWORDS = sastrawi_stopwords.union(additional_stopwords)

def clean_text(text: str) -> str:
    """
    Standardisasi pra-pemrosesan teks sesuai spesifikasi CRISP-DM pada Proposal:
    1. Case Folding: Mengubah seluruh karakter ke huruf kecil (lowercase).
    2. Cleansing/Filtering: Menghilangkan tag HTML, URL, email, mention, hashtag.
    3. Punctuation & Digit Removal: Menghilangkan tanda baca dan angka numerik.
    4. Whitespace Normalization: Menghilangkan spasi ganda dan newline.
    5. Stopword Removal: Membuang kata fungsional bahasa Indonesia.
    """
    if not isinstance(text, str):
        return ""
    
    # 1. Case Folding
    text = text.lower()
    
    # 2. Cleansing: Hapus tag HTML
    text = re.sub(r'<[^>]+>', ' ', text)
    
    # Hapus tautan URL
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    
    # Hapus email
    text = re.sub(r'\S+@\S+', ' ', text)
    
    # Hapus mention @username dan hashtag #tag
    text = re.sub(r'[@#]\S+', ' ', text)
    
    # Hapus escape sequence seperti \n, \t, \r, &nbsp;, dll
    text = re.sub(r'&\w+;', ' ', text)
    text = re.sub(r'\\[nrt]', ' ', text)
    
    # 3. Punctuation & Digits removal
    # Pertahankan hanya huruf alfabet
    text = re.sub(r'[^a-z\s]', ' ', text)
    
    # 4. Tokenizing & Stopword Removal
    tokens = text.split()
    tokens = [word for word in tokens if word not in ALL_STOPWORDS and len(word) > 2]
    
    # Gabungkan kembali menjadi teks bersih
    cleaned = " ".join(tokens)
    return cleaned

if __name__ == "__main__":
    sample = "Klaim VIRAL!! Anies Baswedan dinyatakan tersangka oleh KPK pada 2024? Simak faktanya di https://t.co/xyz #hoaks!!"
    print("Original:", sample)
    print("Cleaned :", clean_text(sample))
