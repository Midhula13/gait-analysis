@echo off
chcp 65001 >nul
echo.
echo ╔═══════════════════════════════════════════════════════════════╗
echo ║          🚶 GAIT ANALYSIS SYSTEM - QUICK LAUNCHER               ║
echo ╚═══════════════════════════════════════════════════════════════╝
echo.
echo Choose an option:
echo.
echo   [1] 🌐 Start Web Dashboard (localhost:5000)
echo   [2] 📹 Analyze Video File (Command Line)
echo   [3] 📄 Generate HTML Report
echo   [4] 🧪 Test with Webcam
echo   [5] ❌ Exit
echo.
set /p choice="Enter your choice (1-5): "

if "%choice%"=="1" (
    echo.
    echo 🚀 Starting Web Dashboard...
    echo 📝 The dashboard will open at http://localhost:5000
    echo.
    python app.py
) else if "%choice%"=="2" (
    echo.
    set /p video_path="Enter video file path: "
    if exist "%video_path%" (
        echo.
        echo 🎥 Analyzing video...
        python analyze_video.py "%video_path%"
    ) else (
        echo ❌ Video file not found!
    )
    pause
) else if "%choice%"=="3" (
    echo.
    set /p video_path="Enter video file path: "
    if exist "%video_path%" (
        echo.
        echo 📄 Generating report...
        python generate_report.py "%video_path%"
    ) else (
        echo ❌ Video file not found!
    )
    pause
) else if "%choice%"=="4" (
    echo.
    echo 🧪 Testing with webcam...
    echo Press 'q' to quit, 'r' to reset
    python test_gait.py
) else if "%choice%"=="5" (
    echo.
    echo 👋 Goodbye!
    exit /b
) else (
    echo ❌ Invalid choice!
    pause
)
