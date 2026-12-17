# Avtomobil va kvartira narxini ML orqali baholash

Flask + Scikit-learn asosidagi demo web-servis. Foydalanuvchi avtomobil yoki kvartira xususiyatlarini kiritadi, Random Forest Regression modeli taxminiy narxni chiqaradi.

## Muhim
Model ichidagi boshlang‘ich ma’lumotlar **sun’iy (synthetic)** tarzda yaratilgan. Bu loyiha ishga tushishi va ML jarayonini namoyish etishi uchun. Natijalar real bozor narxini kafolatlamaydi. Haqiqiy baholash uchun real e’lonlar ma’lumotlari bilan `train_models.py` dagi datasetlarni almashtirib, modelni qayta o‘qitish kerak.

## Ishga tushirish (Windows / VS Code)
1. ZIP faylni oching va loyiha papkasini VS Code’da oching.
2. Terminalda virtual muhit yarating:
   ```bash
   python -m venv .venv
   ```
3. Faollashtiring:
   ```powershell
   .venv\\Scripts\\activate
   ```
   macOS/Linux: `source .venv/bin/activate`
4. Kutubxonalarni o‘rnating:
   ```bash
   pip install -r requirements.txt
   ```
5. Model fayllarini yaratish/o‘qitish:
   ```bash
   python train_models.py
   ```
6. Web ilovani ishga tushiring:
   ```bash
   python app.py
   ```
7. Brauzerda `http://127.0.0.1:5000` manzilini oching.

## Loyihada
- `app.py` — Flask web ilova va prediction endpoint/forma
- `train_models.py` — sintetik dataset yaratish va 2 ta regression modelini o‘qitish
- `models/` — tayyorlangan model fayllari
- `templates/index.html` — interfeys
- `static/style.css` — dizayn
- `data/` — model uchun namunaviy CSV ma’lumotlar

## ML pipeline
- Regression: narx — uzluksiz son qiymati
- OneHotEncoder: kategorik ustunlarni sonli formatga o‘tkazish
- RandomForestRegressor: bir nechta daraxtlar natijasini birlashtirib narxni taxmin qilish
- `handle_unknown="ignore"`: yangi kategoriya kiritilsa, model xatoga tushmasligi uchun

## Kiritiladigan maydonlar
Avtomobil: ishlab chiqarilgan yil, probeg, motor hajmi, ot kuchi, yoqilg‘i, uzatma, marka.
Kvartira: xonalar, maydon (m²), qavat, binoning qavatlari soni, tuman, holati, bino turi.


## Render.com ga deploy qilish
1. Fayllarni GitHub repository'ga yuklang.
2. Render.com saytida New -> Blueprint orqali repository'ni ulang.
3. Qo'lda Web Service yaratsangiz:
   - Runtime: Python 3
   - Build Command: `pip install -r requirements.txt && python train_models.py`
   - Start Command: `gunicorn app:app`
   - Instance Type: Free
4. Deploy tugagach, Render bergan `onrender.com` URL orqali saytni oching.

Model fayllari build vaqtida qayta yaratiladi. Dataset demo uchun sun'iy ma'lumotlardan tuzilgan; natijalar real bozor narxini kafolatlamaydi.
