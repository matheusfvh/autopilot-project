# Script para executar processamento de vídeos
$python_exe = "F:/ProjetosPython/autopilot-project/venv/Scripts/python.exe"
$script_path = "F:\ProjetosPython\autopilot-project\src\lane_detection.py"

# Executar com opção 2 (vídeos)
$proc = Start-Process -FilePath $python_exe -ArgumentList $script_path -NoNewWindow -PassThru -InputObject "2"
$proc.WaitForExit()
