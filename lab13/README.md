# Лабораторная работа 13 — Alpha-демонстратор

Сквозной локальный демонстратор поиска референсов сцен (`1.0-scene-refs`) с проверкой состояния (`/health`), поиском (`POST /search`), фиксацией выбора человека (`POST /feedback`), обработкой ошибок и контролируемым `fallback`.

## Запуск и запись демонстрации
```powershell
cd C:\Users\pesti\Desktop\lab13
python record_demo.py