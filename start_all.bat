@echo off
chcp 65001 >nul

REM 切换到脚本所在目录（双击运行时工作目录可能不对）
cd /d "%~dp0"

echo ====================================
echo  Simple RAG (LangChain版) 启动脚本
echo  目录: %~dp0
echo  端口: 8001 (与原版 8000 并行)
echo ====================================
echo.

REM 检查虚拟环境
if not exist "venv" (
    echo 未找到 venv，正在创建...
    python -m venv venv
    if errorlevel 1 (
        echo [错误] 创建虚拟环境失败，请确认 Python 已安装
        pause
        exit /b 1
    )
)

REM 激活虚拟环境
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo [错误] 激活虚拟环境失败
    pause
    exit /b 1
)

REM 加载 .env（如果存在）
if exist ".env" (
    for /f "usebackq tokens=1,2 delims==" %%a in (".env") do (
        if not "%%a"=="" (
            set "line=%%a"
            if not "!line:~0,1!"=="#" set %%a=%%b
        )
    )
    echo 已加载 .env 配置
)

echo.
echo [1/3] 启动 Celery Worker...
start "Celery Worker (LC)" cmd /k "call venv\Scripts\activate.bat && celery -A celery_app worker --loglevel=info --pool=solo --without-mingle --without-gossip --without-heartbeat"

timeout /t 2 >nul

echo [2/3] 启动 FastAPI (端口 8001)...
start "FastAPI Server (LC)" cmd /k "call venv\Scripts\activate.bat && python main.py"

timeout /t 2 >nul

echo.
echo ====================================
echo  启动完成！
echo  后端 API : http://localhost:8001
echo  API 文档 : http://localhost:8001/docs
echo  前端配置 : 将 API_BASE_URL 改为 http://localhost:8001
echo ====================================
echo.

REM 如果配置了 LangSmith，提示追踪地址
if defined LANGCHAIN_API_KEY (
    if not "%LANGCHAIN_API_KEY%"=="your_langsmith_api_key_here" (
        echo  LangSmith 追踪: https://smith.langchain.com/projects
    )
)

echo 按任意键关闭此窗口（不影响后台服务）...
pause >nul
echo 按任意键关闭此窗口（不影响后台服务）...
pause >nul
