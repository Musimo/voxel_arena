@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

:: Настройки
set "OUTPUT_FILE=_PROJECT_COMBINED.txt"
set "SCRIPT_NAME=%~nx0"

:: Удаляем старый выходной файл если есть
if exist "%OUTPUT_FILE%" del "%OUTPUT_FILE%"

:: Записываем заголовок
echo ================================================================== >> "%OUTPUT_FILE%"
echo COMBINED PROJECT - %date% %time% >> "%OUTPUT_FILE%"
echo ================================================================== >> "%OUTPUT_FILE%"
echo. >> "%OUTPUT_FILE%"

:: Обходим все файлы рекурсивно
for /r %%F in (*) do (
    set "FILEPATH=%%F"
    set "FILENAME=%%~nxF"
    
    :: Пропускаем сам батник и выходной файл
    if /i not "!FILENAME!"=="%SCRIPT_NAME%" (
        if /i not "!FILENAME!"=="%OUTPUT_FILE%" (
            :: Получаем относительный путь
            set "RELPATH=!FILEPATH:%CD%\=!"
            
            echo Processing: !RELPATH!
            
            echo ================================================================== >> "%OUTPUT_FILE%"
            echo FILE: !RELPATH! >> "%OUTPUT_FILE%"
            echo ================================================================== >> "%OUTPUT_FILE%"
            echo. >> "%OUTPUT_FILE%"
            type "%%F" >> "%OUTPUT_FILE%" 2>nul
            echo. >> "%OUTPUT_FILE%"
            echo. >> "%OUTPUT_FILE%"
        )
    )
)

echo.
echo Done! Result saved to: %OUTPUT_FILE%
pause