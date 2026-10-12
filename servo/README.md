# Серво переключения плоттер ↔ 3D-принтер

- Arduino Uno (CH340, `/dev/serial/by-id/usb-1a86_USB2.0-Serial-if00-port0`) подключена к Raspberry Pi
  и прошита **Klipper** как второй контроллер `[mcu uno]`; серво на пине **D9 = PB1** (`[servo switch]`).
- Конфиг: `servo_switch.cfg` (на Pi: `~/printer_data/config/servo_switch.cfg`, подключён `[include]` в printer.cfg).
  Без `initial_angle`: при старте сигнала нет, серво стоит, где стояло.
- Прошивка: на Pi `~/klipper`, конфиг сборки `klipper_config.uno` (минимальный, без датчиков; модули Creality
  `dirzctl.c hx711s.c` временно убираются из `src/Makefile`, иначе не влезает в 2 КБ ОЗУ):
  `make KCONFIG_CONFIG=.config.uno OUT=out_uno/` →
  `avrdude -p atmega328p -c arduino -P <dev> -b 115200 -D -U flash:w:out_uno/klipper.elf.hex:i`.
- Управление: `SET_SERVO SERVO=switch ANGLE=<deg>`, снять сигнал: `SET_SERVO SERVO=switch WIDTH=0`.
- Страница настройки: **http://192.168.0.115/servo.html** (файл `servo_switch.html`, лежит в `~/mainsail/`).
  Плавное движение с заданной скоростью, мягкие пределы MIN/MAX, СТОП (Esc), сохранённые положения
  (перпендикуляр / плоттер / принтер) — всё хранится в базе Moonraker (namespace `servo_switch`).
- После настройки: перенести MIN/MAX в `minimum/maximum_pulse_width` (жёсткий предел в Klipper) и сделать
  макросы `PLOTTER_MODE` / `PRINTER_MODE`.
