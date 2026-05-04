# Hesabat (Azərbaycan dili) — Azərbaycan dili üçün ASR pipeline

## Qısa icmal
Bu layihədə Azərbaycan dili üçün avtomatik nitq tanıma (ASR) pipeline-ı quruldu. Part A mərhələsində `openai/whisper-tiny` modeli ilə inferens aparılıb, WER/CER hesablanıb. Part B mərhələsində isə kiçik subset üzərində fine-tuning cəhdi edilib və baza model ilə müqayisə aparılıb. Resurs məhdudiyyətinə görə sürətli və kiçik `google/fleurs` (az_az) datasetindən istifadə olunub; Common Voice isə opsional alternativ kimi saxlanılıb.

## C1. Çətinliklər və həllər
- **Dataset həcmi və yükləmə vaxtı**: Common Voice böyük olduğundan qısa deadline üçün əlverişli deyil. Həll: FLEURS kimi kiçik dataset ilə pipeline-ı texniki cəhətdən düzgün qurmaq.
- **Azərbaycan dilində normalizasiya**: Durğu işarələri və yazılış fərqləri WER/CER-i artıra bilər. Həll: minimal text normalizasiya (lowercase, punctuation removal, whitespace normalization).
- **Compute məhdudiyyəti (CPU)**: GPU olmadıqda fine-tuning çox yavaş gedir. Həll: kiçik train/val subset + az epoch, ən yaxşı checkpoint-in seçilməsi (`load_best_model_at_end=True`).

## C2. Nəticələrin təhlili
- **Part A nəticələri**: WER = 46.26%, CER = 12.08%.
- **Part B nəticələri (20 nümunə eval)**:
	- Baza model: WER = 161.38%, CER = 143.00%
	- Fine-tuned model: WER = 93.97%, CER = 46.20%

**Qiymətləndirmə:** Bu nəticələr kiçik dataset və CPU resursları nəzərə alınanda baseline üçün qənaətbəxşdir. Daha böyük dataset və daha uzun fine-tuning ilə nəticələr yaxşılaşa bilər.

**Qeyd:** İstifadə olunan `transformers` versiyası səbəbilə training zamanı `eval_wer`/`eval_cer` logları yazılmadı; buna görə qrafikdə yalnız train loss göstərilir.

**Tipik səhvlər:**
- Fonetik olaraq yaxın səslərin qarışdırılması.
- Nadir sözlərdə və xüsusi adlarda leksik səhvlər.
- Sürətli və ya aşağı keyfiyyətli audio üçün yüksək WER.

**Audio şəraiti:**
- Təmiz, tək danışan və fon səsi az olan audio daha yaxşı nəticə verir.
- Fon səsi yüksək olan, aksentli və ya sürətli nitqdə performans azalır.

## C3. Yaxşılaşdırma yolları
**Production üçün:**
- Daha böyük və balanslı Azərbaycan dili datasetləri toplamaq.
- Domain-adapted fine-tuning (məsələn, call-center, news).
- Real-time inferens üçün quantization və model optimizasiyası.

**Daha çox resurs olsaydı, növbəti addımlar:**
1) Common Voice az + əlavə yerli datasetlər ilə daha stabil fine-tuning.
2) Dilə uyğun normalizasiya (ə, ğ, ş, ç və s. üçün qaydalar), punctuation modeli.
3) Dil modeli və post-processing ilə leksik səhvləri azaltmaq.

**Ən böyük problem (1 cümlə):**
Azərbaycan dili üçün ən böyük problem keyfiyyətli və balanslı transkripsiyalı data tapmaq və onu müxtəlif audio şəraitlərini təmsil edəcək şəkildə balanslamaqdır.

## Nəticələri necə əlavə etməli
`results/part_a_summary.md`, `results/part_b_comparison.csv` və `results/part_b_training_curves.png` fayllarındakı rəqəmləri `README.md`-dəki “TBD” hissələrinə köçürün.
