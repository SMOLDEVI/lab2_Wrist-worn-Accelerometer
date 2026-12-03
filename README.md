# Лабораторная работа: Визуализация траекторий UCI ADL и 3D-анимация расчёски (Blender + OpenGL)

Реализация **Варианта 2**:
1. Изучен датасет **Dataset for ADL Recognition with Wrist-worn Accelerometer** (UCI Machine Learning Repository, 14 классов, 32 Гц, диапазон `[-1.5g; +1.5g]`, 6 бит на ось).
2. Выполнена реконструкция и 3D-визуализация траекторий различных классов действий (`Comb_hair`, `Brush_teeth`, `Drink_glass`, `Pour_water`, `Walk`, `Climb_stairs`).
3. В **Blender 5.3.0** создана 3D-модель расчёски (класс **`Comb_hair`**) с эргономичной ручкой, золотистым кольцом, декоративной полосой и двумя секциями зубьев (редкими и частыми), экспортированная в `.obj` + `.mtl`.
4. Написано и скомпилировано интерактивное **OpenGL**-приложение (C++ / Win32 / OpenGL) для визуализации 3D-траектории и анимации 3D-модели расчёски с живым осциллографом ускорений.

## Структура проекта

- `dataset/HMP_Dataset/` — распакованный датасет UCI ADL (`MANUAL.TXT`, 14 классов).
- `analyze_and_visualize_adl.py` — парсинг датасета, разделение гравитации и линейного ускорения (фильтр Баттерворта), двойное интегрирование с компенсацией дрейфа, построение графиков и экспорт `trajectories_opengl.txt`.
- `plots/` — сохранённые визуализации:
  - `01_dataset_overview.png` — распределение записей по 14 классам;
  - `02_trajectories_6classes.png` — 3D-траектории 6 различных классов;
  - `03_comb_hair_detailed.png` — детальный разбор `Comb_hair` (ускорение, скорость, 3D-траектория);
  - `04_comb_hair_comparison.png` — сравнение траекторий `Comb_hair` разных добровольцев;
  - `05_opengl_preview.png` — снимок работы OpenGL-визуализатора.
- `blender/create_comb_blender.py` — скрипт генерации 3D-модели расчёски в Blender.
- `blender/comb_model.blend` — исходный файл сцены Blender.
- `blender/comb_blender_preview.png` — студийный рендер расчёски из Blender.
- `models/comb_model.obj`, `models/comb_model.mtl` — экспортированная из Blender 3D-модель для OpenGL.
- `opengl_viewer/main.cpp` — исходный код OpenGL-визуализатора (C++17).
- `lab7_adl_opengl.exe` — готовый исполняемый файл.
- `run_opengl_viewer.bat` — быстрый запуск OpenGL-визуализатора.

## Запуск и управление в OpenGL

Двойной клик по `run_opengl_viewer.bat` или запуск `.\lab7_adl_opengl.exe`.

- **ЛКМ + мышь** — вращение камеры вокруг 3D-сцены;
- **ПКМ + мышь** — панорамирование;
- **Колесо мыши** — приближение/отдаление;
- **`1`–`6`** — переключение класса траектории (`1`: `Comb_hair`, `2`: `Brush_teeth`, `3`: `Drink_glass`, `4`: `Pour_water`, `5`: `Walk`, `6`: `Climb_stairs`);
- **`Space`** — пауза / воспроизведение;
- **`←` / `→`** — покадровый шаг;
- **`+` / `-`** — скорость воспроизведения (`0.25x` – `3.0x`);
- **`T`** — показать / скрыть полную траекторию;
- **`V`** — показать / скрыть вектор ускорения;
- **`R`** — сбросить положение камеры;
- **`F12`** — сохранить скриншот (`opengl_screenshot.bmp`).

## Пересборка (при необходимости)

```powershell
# 1. Пересчёт траекторий и графиков:
..\lab5_mediapipe\.venv\Scripts\python.exe analyze_and_visualize_adl.py

# 2. Перегенерация 3D-модели в Blender:
& "D:\SteamLibrary\steamapps\common\Blender\blender.exe" --background --python blender\create_comb_blender.py

# 3. Перекомпиляция OpenGL-приложения:
g++ -O2 -std=c++17 opengl_viewer\main.cpp -o lab7_adl_opengl.exe -lopengl32 -lglu32 -lgdi32 -luser32
```
