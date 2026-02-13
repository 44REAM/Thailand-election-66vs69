# 🗳️ การวิเคราะห์การเลือกตั้งไทย: เปรียบเทียบ 2566 vs 2569


## 📌 ที่มาของข้อมูล (Data Sources)
ข้อมูลที่ใช้ในการวิเคราะห์มาจากแหล่งข้อมูลสาธารณะดังนี้:

- **ข้อมูลปี 2569 (2026):** [Thai Election 2026 Data Fetcher](https://github.com/n1punp/thai-election-2026-data-fetcher)
- **ข้อมูลปี 2566 (2023):** [Google Sheets Data Source](https://docs.google.com/spreadsheets/d/1WE1yZ6TeyS0-40TWS8OupULc8I_JiWTAo5fm3OCozIo)

## 🚀 การติดตั้งและใช้งาน (Installation & Usage)

### 1. ติดตั้ง Library ที่จำเป็น
รันคำสั่งต่อไปนี้เพื่อติดตั้ง dependencies:
```bash
pip install -r requirements.txt
```

### 2. การเตรียมข้อมูล (Preprocessing)
หากต้องการประมวลผลข้อมูลใหม่จากไฟล์ต้นฉบับ (`ECT report 66.xlsx`, `constituency_details_augmented.csv`) ให้รันคำสั่ง:
```bash
python preprocess_data.py
```
*ขั้นตอนนี้จะสร้างไฟล์ `.parquet` สำหรับใช้งานใน dashboard*

### 3. การรันโปรแกรม (Run Application)
พิมพ์คำสั่งนี้เพื่อเปิดหน้า Web Application:
```bash
streamlit run web_analysis.py
```


## 📂 โครงสร้างไฟล์ (File Structure)
- `web_analysis.py`: ไฟล์หลักสำหรับรัน Streamlit Application
- `preprocess_data.py`: สคริปต์สำหรับจัดการและทำความสะอาดข้อมูลดิบ
- `requirements.txt`: รายชื่อ Library ที่ต้องใช้
- `*.parquet`: ไฟล์ข้อมูลที่ผ่านการประมวลผลแล้ว
