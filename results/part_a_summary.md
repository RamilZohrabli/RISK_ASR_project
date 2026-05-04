# Part A — Baseline (Azerbaijani ASR)

- Model: `openai/whisper-small`
- Dataset: `mozilla-foundation/common_voice_17_0` / `az` (split: `test`)
- Samples: 50

| Metric | Value |
|---|---:|
| Avg WER (%) | 46.26 |
| Avg CER (%) | 12.08 |

## Best 5 (lowest WER)

- id: `1817` | WER: 16.67% | CER: 3.95%
  - ref: yenə də şengen zonası bu baxımdan bir qədər tək dövlət funksiyasına malikdir
  - hyp:  Yenə də şəngin zonası bu baxımdan bir qədə tək dövlət funksiyasına malikdir.
- id: `1784` | WER: 20.69% | CER: 4.85%
  - ref: qrenlandiyada əhali seyrək yerləşib. norveç dastanlarında deyilir ki kürən erik adam öldürdüyü üçün i̇slandiyadan sürgün edilərkən qərbə doğru yol alır və burada qrenlandiyanı kəşf edərək onu belə adlandırır
  - hyp:  Grinlandiya da əhali seyrək iləşib. Norveç dastanlarında deyilir ki, kürən ərik adam öldürdüyü üçün İslandiyadan sürgün edilərkən qərbə doğru yol alır və burada Grinlandiyanı kəşv edərək onu belə adlandırır.
- id: `1807` | WER: 21.05% | CER: 6.85%
  - ref: i̇talyan dili əyalətdə işləyənlərin əksəriyyəti tərəfindən gündəlik istifadə olunan dildir latın dili isə adətən dini mərasimlərdə istifadə olunur
  - hyp:  İtalyan dili əyalətdə işləyənlərləki siriyyəti tərəfindən günlərik istifadə olunan dildir. Latın dili isə adətən deyini mərasimlərdə istifadə olunur.
- id: `1893` | WER: 26.32% | CER: 8.40%
  - ref: sundarban dünyanın ən böyük sahilyanı manqrov bölgəsidir və sahildən banqladeş və hindistanın içərilərinə doğru 80 km 50 mil uzanır
  - hyp:  Sundarban dünyanın ən böyük sahiliyanı Mangurov bölgəsidir. Və sahildən Bangaladır və Hindistanın inşərlərinə doğru 60 km, 50 mil uzanır.
- id: `1881` | WER: 30.00% | CER: 6.62%
  - ref: hər hansı bir məktəb ekskursiyasını virtual olaraq paylaşmaq bu ekskursiyanı əks etdirmək və gələcək dərslərdə təcrübələrimizi bölüşmək üçün əla yoldur
  - hyp:  Hər hansı bir məkləb ekskursiyasını virtuolara paylaşmaq, bu ekskursiyanı əksətdirəmə və gələcət dərslərdə təcrübələrimizi bölüşmək üçün əla yoldur.

## Worst 5 (highest WER)

- id: `1953` | WER: 71.43% | CER: 34.43%
  - ref: onun sonradan köçürüldüyü addenbruk xəstəxanası kembricdə idi
  - hyp:  Onun sonradan çəsirildi Adın Bruq xəstəxanası Cambridge deyildi.
- id: `1674` | WER: 68.75% | CER: 19.05%
  - ref: bölgələrin bəzilərində suyu 1 dəqiqə qaynatmaq yetərli olsa da digərlərində bu bir neçə dəqiqə çəkə bilər
  - hyp:  Bölgələrin bəzlərində suyu bir dəyəqə qaynatmağı yetəllə olsala, digərlərinə bu bir neçələyə qəcəkə bilər.
- id: `1801` | WER: 68.42% | CER: 15.44%
  - ref: honkonqun siluetini yaradan binaların düzülüşünü viktoria limanının suları ilə ortaya çıxan cazibədar parıltılı bir histoqram ilə müqayisə etmək olar
  - hyp:  Hong Kong'un silüvətini yaradan binaların üzülüşünü, Victoria Limanı'nın suları ilə ortaya çıxınca azbədər paralıdılı bir istogrami ilə müqahisə etmək olar.
- id: `1892` | WER: 65.00% | CER: 13.04%
  - ref: bura britaniya kolonistlərinin mənimsədikləri yerdir buna görə də əgər bölgənin müstəmləkə tarixi ilə əlaqəli bir dəlil axtarırsınızsa buradan başlaya bilərsiniz
  - hyp:  Bura, Britani qalanistlərinin mənimsədikləri yeridir. Buna görə də, əcər böygənin müstəmnəki tarixilələ qəlibirli dəril axtarırsınızsa, buradan başlayabilirsiniz.
- id: `1800` | WER: 64.71% | CER: 18.88%
  - ref: körpünün istifadəyə verilişi 2017-ci ilin sentyabr ayına yəni braziliya gömrük nəzarəti məntəqələrinin işlərini bitirəcəyi vaxta planlaşdırılır
  - hyp:  Çörpünün istifadəyə verilişi 2017-ci Ebrahimə, yəni, Brazi ilə gömlük nəzarəti məntəgələrinin işlərinə bitirəcəyə vəxudda planlaşdırılır.
