#!/usr/bin/env python3
"""
Bilge-9B-base için PyQt6 arayüzü.

Kurulum:
    pip install PyQt6 torch transformers accelerate
    pip install bitsandbytes     # isteğe bağlı: 4-bit / 8-bit yükleme için

Çalıştırma:
    python bilge_arayuz.py

Not: "base" modeller sohbet için değil, metin tamamlama için eğitilmiştir.
Bu yüzden arayüz bir "playground" gibi çalışır: istemi yazarsınız, model devamını getirir.
"""
import os
import sys
import time
import threading
import html

# Windows'ta Triton derleyicisi (CUDA Toolkit + C derleyici) gerektirmesin diye
# torch.compile / dynamo kapatılır. torch import edilmeden ÖNCE ayarlanmalı.
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TRITON_INTERPRET", "1")

from PyQt6.QtCore import Qt, QThread, QSettings, pyqtSignal
from PyQt6.QtGui import QFont, QKeySequence, QShortcut, QTextCursor
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QGroupBox, QLabel, QLineEdit, QPushButton, QComboBox, QCheckBox, QSpinBox,
    QDoubleSpinBox, QPlainTextEdit, QTabWidget, QSplitter, QFileDialog,
    QMessageBox,
)

VARSAYILAN_MODEL = "BILGEM-AI/Bilge-9B-base"

ORNEKLER = {
    "(boş)": "",
    "Cümle tamamlama": "Türkiye'nin en kalabalık şehri İstanbul'dur. Bursa ise",
    "Few-shot soru-cevap": (
        "Soru: Türkiye'nin başkenti neresidir?\nCevap: Ankara\n\n"
        "Soru: Suyun kaynama noktası deniz seviyesinde kaç derecedir?\nCevap: 100 °C\n\n"
        "Soru: Hidrojenin kimyasal sembolü nedir?\nCevap:"
    ),
    "Few-shot çeviri (TR→EN)": (
        "Türkçe: Bugün hava çok güzel.\nİngilizce: The weather is very nice today.\n\n"
        "Türkçe: Yarın toplantıya katılacağım.\nİngilizce: I will attend the meeting tomorrow.\n\n"
        "Türkçe: Yanma odasındaki basınç hızla yükseldi.\nİngilizce:"
    ),
    "Metin özetleme": (
        "Metin: Hidrojen, yanma sonucunda karbondioksit yerine yalnızca su buharı üretir. "
        "Ancak alev hızı yüksektir ve geri tepme riski taşır; bu nedenle yakıcı tasarımı "
        "doğal gaza göre daha dikkat gerektirir.\n\nKısa özet:"
    ),
}


# --------------------------------------------------------------------------- #
#  Model yükleme (arka plan iş parçacığı)
# --------------------------------------------------------------------------- #
class ModelYukleyici(QThread):
    tamam = pyqtSignal(object, object, str)   # model, tokenizer, bilgi metni
    hata = pyqtSignal(str)
    durum = pyqtSignal(str)

    def __init__(self, yol, dtype, nicemleme, cihaz, uzak_kod):
        super().__init__()
        self.yol, self.dtype, self.nicemleme = yol, dtype, nicemleme
        self.cihaz, self.uzak_kod = cihaz, uzak_kod

    def run(self):
        try:
            self.durum.emit("Kütüphaneler yükleniyor…")
            import torch
            import transformers
            from transformers import AutoTokenizer, AutoModelForCausalLM

            self.durum.emit("Tokenizer yükleniyor…")
            tok = AutoTokenizer.from_pretrained(self.yol, trust_remote_code=self.uzak_kod)

            kw = {"trust_remote_code": self.uzak_kod}

            # dtype parametresi adı transformers sürümüne göre değişiyor
            try:
                from packaging.version import Version
                yeni = Version(transformers.__version__) >= Version("4.56")
            except Exception:
                yeni = False
            dtype_anahtar = "dtype" if yeni else "torch_dtype"
            dtype_map = {
                "auto": "auto",
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32,
            }
            kw[dtype_anahtar] = dtype_map[self.dtype]

            cuda_var = torch.cuda.is_available()
            cpu_modu = self.cihaz == "CPU" or (self.cihaz == "Otomatik" and not cuda_var)

            if self.nicemleme != "Yok":
                from transformers import BitsAndBytesConfig
                if self.nicemleme == "8-bit":
                    kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
                else:
                    kw["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.bfloat16 if cuda_var else torch.float32,
                    )
                if cuda_var and not cpu_modu:
                    kw["device_map"] = {"": 0} if self.cihaz == "CUDA" else "auto"

            elif not cpu_modu:
                if self.cihaz == "CUDA" and not cuda_var:
                    raise RuntimeError("CUDA bulunamadı. PyTorch'un CUDA sürümü kurulu mu?")
                kw["device_map"] = {"": 0} if self.cihaz == "CUDA" else "auto"

            self.durum.emit("Model yükleniyor (9B için birkaç dakika sürebilir)…")
            print(f"[yükleyici] ayarlar: {kw}", flush=True)
            model = AutoModelForCausalLM.from_pretrained(self.yol, **kw)
            if cpu_modu and "device_map" not in kw:
                model = model.to("cpu")
            print("[yükleyici] from_pretrained bitti", flush=True)
            model.eval()
            self.durum.emit("Model hazır, bilgi toplanıyor…")

            try:
                bilgi = self._bilgi(model, tok)
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                bilgi = (f"Model yüklendi ancak bilgi toplanamadı: "
                         f"{type(e).__name__}: {e}")
            print("[yükleyici] bilgi toplandı, sinyal gönderiliyor", flush=True)
            self.tamam.emit(model, tok, bilgi)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            self.hata.emit(
                f"{type(e).__name__}: {e}\n\n"
                f"Çalışan Python:\n{sys.executable}\n\n"
                f"Eksik paket varsa şu komutla kurun:\n"
                f'"{sys.executable}" -m pip install torch transformers accelerate'
            )

    def _bilgi(self, model, tok):
        cfg = model.config
        try:
            ilk_cihaz = next(model.parameters()).device
        except StopIteration:
            ilk_cihaz = getattr(model, "device", "?")

        satir = [
            f"Model yolu        : {self.yol}",
            f"Mimari            : {', '.join(getattr(cfg, 'architectures', None) or ['?'])}",
            f"model_type        : {getattr(cfg, 'model_type', '?')}",
        ]
        try:
            n = sum(p.numel() for p in model.parameters())
            satir.append(f"Parametre sayısı  : {n / 1e9:.2f} milyar")
        except Exception:
            pass
        satir += [
            f"Cihaz             : {ilk_cihaz}",
            f"Veri tipi         : {getattr(model, 'dtype', '?')}",
        ]
        try:
            satir.append(f"Bellek kullanımı  : {model.get_memory_footprint() / 1e9:.2f} GB")
        except Exception:
            pass
        satir.append("")
        satir.append("— Yapılandırma —")
        for anahtar in (
            "hidden_size", "intermediate_size", "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads", "vocab_size",
            "max_position_embeddings", "rope_theta", "sliding_window",
            "hidden_act", "tie_word_embeddings",
        ):
            if hasattr(cfg, anahtar):
                satir.append(f"{anahtar:<26}: {getattr(cfg, anahtar)}")
        satir.append("")
        satir.append("— Tokenizer —")
        satir.append(f"Sınıf             : {tok.__class__.__name__}")
        try:
            satir.append(f"Sözlük boyutu     : {len(tok)}")
        except Exception:
            pass
        try:
            satir.append(f"Özel tokenlar     : {tok.special_tokens_map}")
        except Exception:
            satir.append("Özel tokenlar     : (okunamadı)")
        satir.append(f"Sohbet şablonu    : {'var' if getattr(tok, 'chat_template', None) else 'yok (base model için beklenen durum)'}")
        try:
            gc = model.generation_config
            satir.append("")
            satir.append("— Varsayılan üretim ayarları —")
            satir.append(str(gc))
        except Exception:
            pass
        return "\n".join(satir)


# --------------------------------------------------------------------------- #
#  Metin üretimi (arka plan iş parçacığı, akış destekli)
# --------------------------------------------------------------------------- #
class Uretici(QThread):
    parca = pyqtSignal(str)
    tamam = pyqtSignal(str)
    hata = pyqtSignal(str)

    def __init__(self, model, tok, istem, ayar):
        super().__init__()
        self.model, self.tok, self.istem, self.ayar = model, tok, istem, ayar
        self._durdur = threading.Event()

    def durdur(self):
        self._durdur.set()

    def run(self):
        try:
            import torch
            from transformers import (
                TextIteratorStreamer, StoppingCriteria, StoppingCriteriaList,
            )

            durdur = self._durdur

            class Durdurucu(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    return torch.full(
                        (input_ids.shape[0],), durdur.is_set(),
                        dtype=torch.bool, device=input_ids.device,
                    )

            hedef_cihaz = next(self.model.parameters()).device
            girdi = self.tok(self.istem, return_tensors="pt")
            girdi.pop("token_type_ids", None)
            girdi = {k: v.to(hedef_cihaz) for k, v in girdi.items()}

            streamer = TextIteratorStreamer(
                self.tok, skip_prompt=True, skip_special_tokens=True
            )
            a = self.ayar
            pad = self.tok.pad_token_id
            if pad is None:
                pad = self.tok.eos_token_id

            kw = dict(
                **girdi,
                streamer=streamer,
                max_new_tokens=a["max_yeni"],
                repetition_penalty=a["tekrar"],
                stopping_criteria=StoppingCriteriaList([Durdurucu()]),
                pad_token_id=pad,
            )
            if hasattr(self.model.generation_config, "disable_compile"):
                kw["disable_compile"] = True
            if a["sicaklik"] > 0:
                kw.update(do_sample=True, temperature=a["sicaklik"],
                          top_p=a["top_p"], top_k=a["top_k"])
            else:
                kw.update(do_sample=False)

            hatalar = []

            def calistir():
                try:
                    with torch.inference_mode():
                        self.model.generate(**kw)
                except Exception as e:  # noqa: BLE001
                    hatalar.append(e)
                    streamer.on_finalized_text("", stream_end=True)

            t0 = time.time()
            t = threading.Thread(target=calistir, daemon=True)
            t.start()

            metin = ""
            dur_dizileri = [s for s in a["dur_dizileri"] if s]
            for parca in streamer:
                onceki = len(metin)
                metin += parca
                konumlar = [metin.find(s) for s in dur_dizileri if s in metin]
                if konumlar:
                    k = min(konumlar)
                    if k > onceki:
                        self.parca.emit(metin[onceki:k])
                    metin = metin[:k]
                    durdur.set()
                    break
                self.parca.emit(parca)
            t.join()

            if hatalar:
                raise hatalar[0]

            sure = max(time.time() - t0, 1e-6)
            n = len(self.tok(metin, add_special_tokens=False).input_ids)
            self.tamam.emit(f"{n} token · {sure:.1f} sn · {n / sure:.1f} token/sn")
        except Exception as e:  # noqa: BLE001
            self.hata.emit(f"{type(e).__name__}: {e}")


# --------------------------------------------------------------------------- #
#  Ana pencere
# --------------------------------------------------------------------------- #
class AnaPencere(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Bilge-9B-base Arayüzü")
        self.resize(1250, 800)
        self.ayarlar = QSettings("BilgeArayuz", "Bilge9B")
        self.model = None
        self.tok = None
        self.yukleyici = None
        self.uretici = None

        self._arayuz_kur()
        self.statusBar().showMessage("Model yüklenmedi.")

    # ---------------------------- arayüz ---------------------------------- #
    def _arayuz_kur(self):
        orta = QWidget()
        self.setCentralWidget(orta)
        ana = QHBoxLayout(orta)

        # ---- sol panel: model + ayarlar ----
        sol = QWidget()
        sol.setMaximumWidth(340)
        sol_l = QVBoxLayout(sol)

        kutu_model = QGroupBox("Model")
        f = QFormLayout(kutu_model)
        self.yol_kutu = QLineEdit(self.ayarlar.value("model_yolu", VARSAYILAN_MODEL))
        gozat = QPushButton("Klasör seç…")
        gozat.clicked.connect(self._klasor_sec)
        self.dtype_kutu = QComboBox()
        self.dtype_kutu.addItems(["auto", "bfloat16", "float16", "float32"])
        self.nicem_kutu = QComboBox()
        self.nicem_kutu.addItems(["Yok", "8-bit", "4-bit"])
        self.cihaz_kutu = QComboBox()
        self.cihaz_kutu.addItems(["Otomatik", "CUDA", "CPU"])
        self.uzak_kod = QCheckBox("trust_remote_code")
        self.yukle_dugme = QPushButton("Modeli yükle")
        self.yukle_dugme.clicked.connect(self._model_yukle)
        f.addRow("Yol / HF adı:", self.yol_kutu)
        f.addRow("", gozat)
        f.addRow("Veri tipi:", self.dtype_kutu)
        f.addRow("Nicemleme:", self.nicem_kutu)
        f.addRow("Cihaz:", self.cihaz_kutu)
        f.addRow("", self.uzak_kod)
        f.addRow(self.yukle_dugme)
        sol_l.addWidget(kutu_model)

        kutu_uretim = QGroupBox("Üretim ayarları")
        g = QFormLayout(kutu_uretim)
        self.max_yeni = QSpinBox(); self.max_yeni.setRange(1, 8192); self.max_yeni.setValue(256)
        self.sicaklik = QDoubleSpinBox(); self.sicaklik.setRange(0.0, 2.0)
        self.sicaklik.setSingleStep(0.05); self.sicaklik.setValue(0.7)
        self.sicaklik.setToolTip("0 = açgözlü (deterministik) üretim")
        self.top_p = QDoubleSpinBox(); self.top_p.setRange(0.05, 1.0)
        self.top_p.setSingleStep(0.05); self.top_p.setValue(0.9)
        self.top_k = QSpinBox(); self.top_k.setRange(0, 1000); self.top_k.setValue(50)
        self.tekrar = QDoubleSpinBox(); self.tekrar.setRange(1.0, 2.0)
        self.tekrar.setSingleStep(0.05); self.tekrar.setValue(1.1)
        self.dur_kutu = QLineEdit()
        self.dur_kutu.setPlaceholderText(r"örn: \n\n ; Soru:  (; ile ayırın)")
        g.addRow("Maks. yeni token:", self.max_yeni)
        g.addRow("Sıcaklık:", self.sicaklik)
        g.addRow("Top-p:", self.top_p)
        g.addRow("Top-k:", self.top_k)
        g.addRow("Tekrar cezası:", self.tekrar)
        g.addRow("Durdurma dizisi:", self.dur_kutu)
        sol_l.addWidget(kutu_uretim)

        kutu_ornek = QGroupBox("Örnek istemler")
        h = QVBoxLayout(kutu_ornek)
        self.ornek_kutu = QComboBox()
        self.ornek_kutu.addItems(ORNEKLER.keys())
        self.ornek_kutu.currentTextChanged.connect(self._ornek_sec)
        h.addWidget(self.ornek_kutu)
        sol_l.addWidget(kutu_ornek)
        sol_l.addStretch()
        ana.addWidget(sol)

        # ---- sağ panel: sekmeler ----
        self.sekmeler = QTabWidget()
        ana.addWidget(self.sekmeler, 1)

        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        mono.setPointSize(11)

        # Sekme 1: Üretim
        uretim = QWidget()
        u = QVBoxLayout(uretim)
        bolucu = QSplitter(Qt.Orientation.Vertical)
        self.istem_kutu = QPlainTextEdit()
        self.istem_kutu.setPlaceholderText(
            "İstemi buraya yazın. Base model metni devam ettirir "
            "(Ctrl+Enter ile üret)."
        )
        self.istem_kutu.setFont(mono)
        self.cikti_kutu = QPlainTextEdit()
        self.cikti_kutu.setReadOnly(True)
        self.cikti_kutu.setFont(mono)
        self.cikti_kutu.setPlaceholderText("Model çıktısı burada akacak…")
        ust = QWidget(); ust_l = QVBoxLayout(ust); ust_l.setContentsMargins(0, 0, 0, 0)
        ust_l.addWidget(QLabel("İstem"))
        ust_l.addWidget(self.istem_kutu)
        alt = QWidget(); alt_l = QVBoxLayout(alt); alt_l.setContentsMargins(0, 0, 0, 0)
        alt_l.addWidget(QLabel("Çıktı"))
        alt_l.addWidget(self.cikti_kutu)
        bolucu.addWidget(ust)
        bolucu.addWidget(alt)
        bolucu.setSizes([280, 420])
        u.addWidget(bolucu, 1)

        dugmeler = QHBoxLayout()
        self.uret_dugme = QPushButton("Üret (Ctrl+Enter)")
        self.uret_dugme.clicked.connect(self._uret)
        self.durdur_dugme = QPushButton("Durdur")
        self.durdur_dugme.setEnabled(False)
        self.durdur_dugme.clicked.connect(self._durdur)
        ekle = QPushButton("Çıktıyı isteme ekle")
        ekle.clicked.connect(self._cikti_isteme_ekle)
        temizle = QPushButton("Çıktıyı temizle")
        temizle.clicked.connect(self.cikti_kutu.clear)
        kaydet = QPushButton("Kaydet…")
        kaydet.clicked.connect(self._kaydet)
        for d in (self.uret_dugme, self.durdur_dugme, ekle, temizle, kaydet):
            dugmeler.addWidget(d)
        dugmeler.addStretch()
        u.addLayout(dugmeler)
        self.sekmeler.addTab(uretim, "Üretim")

        # Sekme 2: Model bilgisi
        self.bilgi_kutu = QPlainTextEdit()
        self.bilgi_kutu.setReadOnly(True)
        self.bilgi_kutu.setFont(mono)
        self.bilgi_kutu.setPlainText("Model henüz yüklenmedi.")
        self.sekmeler.addTab(self.bilgi_kutu, "Model bilgisi")

        # Sekme 3: Tokenizer
        tk = QWidget()
        t = QVBoxLayout(tk)

        self.tk_giris = QPlainTextEdit()
        self.tk_giris.setPlaceholderText("Tokenlaştırmak istediğiniz metni yazın…")
        self.tk_giris.setMaximumHeight(120)
        self.tk_giris.setFont(mono)
        # Canlı mod açıksa metin değiştiğinde otomatik tetikle
        self.tk_giris.textChanged.connect(self._canli_tokenlastir)

        tk_bar = QHBoxLayout()
        tk_dugme = QPushButton("Tokenlaştır")
        tk_dugme.clicked.connect(self._tokenlastir)

        self.chk_ozel_token = QCheckBox("Özel tokenleri ekle")
        self.chk_ozel_token.setChecked(False)
        self.chk_ozel_token.stateChanged.connect(self._tokenlastir)

        self.chk_canli = QCheckBox("Yazarken anlık güncelle")
        self.chk_canli.setChecked(True)

        btn_kopyala = QPushButton("ID'leri Kopyala")
        btn_kopyala.clicked.connect(self._id_kopyala)

        tk_bar.addWidget(tk_dugme)
        tk_bar.addWidget(self.chk_ozel_token)
        tk_bar.addWidget(self.chk_canli)
        tk_bar.addStretch()
        tk_bar.addWidget(btn_kopyala)

        self.tk_sonuc = QTextEdit()
        self.tk_sonuc.setReadOnly(True)
        self.tk_sonuc.setFont(mono)

        t.addWidget(self.tk_giris)
        t.addLayout(tk_bar)
        t.addWidget(self.tk_sonuc, 1)
        self.sekmeler.addTab(tk, "Tokenizer")

        QShortcut(QKeySequence("Ctrl+Return"), self, activated=self._uret)

    # ---------------------------- olaylar --------------------------------- #
    def _klasor_sec(self):
        yol = QFileDialog.getExistingDirectory(self, "Model klasörünü seçin")
        if yol:
            self.yol_kutu.setText(yol)

    def _ornek_sec(self, ad):
        if ad != "(boş)":
            self.istem_kutu.setPlainText(ORNEKLER[ad])

    def _model_yukle(self):
        yol = self.yol_kutu.text().strip()
        if not yol:
            QMessageBox.warning(self, "Uyarı", "Model yolu veya Hugging Face adı girin.")
            return
        self.ayarlar.setValue("model_yolu", yol)
        self.yukle_dugme.setEnabled(False)
        self.uret_dugme.setEnabled(False)
        self.yukleyici = ModelYukleyici(
            yol, self.dtype_kutu.currentText(), self.nicem_kutu.currentText(),
            self.cihaz_kutu.currentText(), self.uzak_kod.isChecked(),
        )
        self.yukleyici.durum.connect(self.statusBar().showMessage)
        self.yukleyici.tamam.connect(self._model_hazir)
        self.yukleyici.hata.connect(self._model_hata)
        self.yukleyici.start()

    def _model_hazir(self, model, tok, bilgi):
        print("[arayüz] _model_hazir çağrıldı", flush=True)
        self.model, self.tok = model, tok
        self.bilgi_kutu.setPlainText(bilgi)
        self.yukle_dugme.setEnabled(True)
        self.uret_dugme.setEnabled(True)
        self.statusBar().showMessage("Model hazır.")
        self.sekmeler.setCurrentIndex(1)

    def _model_hata(self, mesaj):
        self.yukle_dugme.setEnabled(True)
        self.uret_dugme.setEnabled(self.model is not None)
        self.statusBar().showMessage("Model yüklenemedi.")
        QMessageBox.critical(self, "Model yüklenemedi", mesaj)

    def _uret(self):
        if self.model is None:
            QMessageBox.information(self, "Bilgi", "Önce modeli yükleyin.")
            return
        if self.uretici is not None and self.uretici.isRunning():
            return
        istem = self.istem_kutu.toPlainText()
        if not istem.strip():
            return
        dur = [s.replace("\\n", "\n") for s in self.dur_kutu.text().split(";")]
        ayar = dict(
            max_yeni=self.max_yeni.value(), sicaklik=self.sicaklik.value(),
            top_p=self.top_p.value(), top_k=self.top_k.value(),
            tekrar=self.tekrar.value(), dur_dizileri=dur,
        )
        self.cikti_kutu.clear()
        self.uret_dugme.setEnabled(False)
        self.durdur_dugme.setEnabled(True)
        self.statusBar().showMessage("Üretiliyor…")
        self.uretici = Uretici(self.model, self.tok, istem, ayar)
        self.uretici.parca.connect(self._parca_geldi)
        self.uretici.tamam.connect(self._uretim_bitti)
        self.uretici.hata.connect(self._uretim_hata)
        self.uretici.start()

    def _parca_geldi(self, parca):
        self.cikti_kutu.moveCursor(QTextCursor.MoveOperation.End)
        self.cikti_kutu.insertPlainText(parca)
        self.cikti_kutu.moveCursor(QTextCursor.MoveOperation.End)

    def _uretim_bitti(self, istatistik):
        self.uret_dugme.setEnabled(True)
        self.durdur_dugme.setEnabled(False)
        self.statusBar().showMessage(istatistik)

    def _uretim_hata(self, mesaj):
        self.uret_dugme.setEnabled(True)
        self.durdur_dugme.setEnabled(False)
        self.statusBar().showMessage("Üretim hatası.")
        QMessageBox.critical(self, "Üretim hatası", mesaj)

    def _durdur(self):
        if self.uretici is not None:
            self.uretici.durdur()
            self.statusBar().showMessage("Durduruluyor…")

    def _cikti_isteme_ekle(self):
        self.istem_kutu.moveCursor(QTextCursor.MoveOperation.End)
        self.istem_kutu.insertPlainText(self.cikti_kutu.toPlainText())

    def _kaydet(self):
        yol, _ = QFileDialog.getSaveFileName(
            self, "Kaydet", "cikti.txt", "Metin dosyası (*.txt)"
        )
        if yol:
            with open(yol, "w", encoding="utf-8") as f:
                f.write(self.istem_kutu.toPlainText() + self.cikti_kutu.toPlainText())

        
    def closeEvent(self, olay):
        if self.uretici is not None and self.uretici.isRunning():
            self.uretici.durdur()
            self.uretici.wait(5000)
        super().closeEvent(olay)
        
    def _canli_tokenlastir(self):
        if self.chk_canli.isChecked() and self.tok is not None:
            self._tokenlastir()

    def _id_kopyala(self):
        if hasattr(self, "son_idler") and self.son_idler:
            QApplication.clipboard().setText(str(self.son_idler))
            self.statusBar().showMessage(f"{len(self.son_idler)} token ID'si panoya kopyalandı.", 3000)

    def _tokenlastir(self):
        if self.tok is None:
            if self.sender() not in (self.chk_ozel_token, self.tk_giris):
                QMessageBox.information(self, "Bilgi", "Önce modeli yükleyin.")
            return

        metin = (self.tk_giris.toPlainText() or self.istem_kutu.toPlainText()).strip()
        if not metin:
            self.tk_sonuc.clear()
            self.son_idler = []
            return

        ozel_ekle = self.chk_ozel_token.isChecked()
        ids = self.tok(metin, add_special_tokens=ozel_ekle).input_ids
        self.son_idler = ids
        tokenlar = self.tok.convert_ids_to_tokens(ids)

        # Verimlilik hesaplamaları
        karakter_sayisi = len(metin)
        token_sayisi = len(ids)
        kelime_sayisi = len(metin.split())
        oran = karakter_sayisi / max(token_sayisi, 1)

        renkler = ["#ffd8d8", "#d8f0ff", "#d8ffd8", "#fff5d8", "#ebd8ff", "#ffe8d8"]
        kutular, liste = [], []

        for i, (tid, tk) in enumerate(zip(ids[:3000], tokenlar)):
            okunabilir = self.tok.decode([tid])
            renk = renkler[i % len(renkler)]
            guvenli = html.escape(okunabilir).replace(" ", "&nbsp;").replace("\n", "↵<br>")
            ipucu = html.escape(f"Sıra: {i} | ID: {tid} | Ham: {tk!r}")
            
            kutular.append(
                f'<span title="{ipucu}" style="background-color:{renk}; color:#111; '
                f'padding:2px 5px; margin:2px; border-radius:4px; '
                f'border:1px solid #bbb; display:inline-block;">{guvenli}</span>'
            )
            liste.append(f"{i:>5}  {tid:>8}  {tk!r:<18} ->  {okunabilir!r}")

        if token_sayisi > 3000:
            liste.append(f"… ({token_sayisi - 3000} token daha)")

        ozet_cubugu = (
            f"<div style='background:#eef2f7; padding:8px; border-radius:6px; margin-bottom:10px; font-family:sans-serif;'>"
            f"<b>Token:</b> {token_sayisi} &nbsp;|&nbsp; "
            f"<b>Karakter:</b> {karakter_sayisi} &nbsp;|&nbsp; "
            f"<b>Kelime:</b> {kelime_sayisi} &nbsp;|&nbsp; "
            f"<b>Verimlilik:</b> {oran:.2f} karakter/token"
            f"</div>"
        )

        self.tk_sonuc.setHtml(
            f"{ozet_cubugu}"
            f"<div style='line-height:2.1; padding:8px; background:#ffffff; border:1px solid #ddd; border-radius:6px; margin-bottom:10px;'>"
            f"{''.join(kutular)}</div>"
            f"<pre style='font-family:Consolas, monospace; font-size:12px;'>{chr(10).join(liste)}</pre>"
        )

def main():
    app = QApplication(sys.argv)
    pencere = AnaPencere()
    pencere.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
