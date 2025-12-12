# 🎬 Como Processar Vídeos com Detecção de Faixas

## Opção 1: Executar Interativamente

```powershell
# Abra o terminal e execute:
cd F:\ProjetosPython\autopilot-project
.\venv\Scripts\python.exe .\src\lane_detection.py

# Ou use o script PowerShell:
.\run_videos.ps1
```

Quando o script iniciar, você verá:
```
Escolha o modo de processamento:
  1. Processar imagem de teste (padrão)
  2. Processar vídeos da pasta data/samples/
```

Digite **2** para processar os vídeos.

---

## Opção 2: Modificar o Script para Processar Automaticamente

Se quiser que o script sempre processe os vídeos sem pedir escolha, edite a linha no `lane_detection.py`:

**De:**
```python
opcao = input("Digite a opção (1 ou 2) [padrão: 1]: ").strip()
```

**Para:**
```python
opcao = "2"  # Sempre processar vídeos
```

---

## O que Acontece

1. **Entrada:** O script lê todos os vídeos de `data/samples/`
   - test_video1.mp4
   - test_video2.mp4
   - test_video3.mp4

2. **Processamento:** Para cada vídeo:
   - ✅ Converte para escala de cinza
   - ✅ Aplica blur Gaussiano
   - ✅ Detecta bordas (Canny)
   - ✅ Aplica máscara ROI
   - ✅ Detecta linhas (Hough)
   - ✅ Otimiza linhas (separa esquerda/direita)
   - ✅ Desenha as faixas detectadas

3. **Saída:** Vídeos processados em `outputs/videos/`
   - processado_test_video1.mp4
   - processado_test_video2.mp4
   - processado_test_video3.mp4

---

## Monitorando o Processamento

O script mostra progresso a cada 30 frames:
```
📹 Processando vídeo: data/samples\test_video1.mp4
   Resolução: 3840x2160
   FPS: 29.97
   Total de frames: 1537

   Processando frames...
   ✓ 30/1537 frames (2.0%)
   ✓ 60/1537 frames (3.9%)
   ...
   ✓ Vídeo processado com sucesso!
   📁 Salvo em: outputs/videos/processado_test_video1.mp4
```

---

## Personalizando o Processamento

Para ajustar como o vídeo é detectado, edite os parâmetros em `lane_detection.py`:

### 1. Blur (suavização)
```python
img_blur = cv2.GaussianBlur(cinza, (5, 5), 0)  # Aumente para (7, 7) se quiser mais suave
```

### 2. Canny (detecção de bordas)
```python
bordas = cv2.Canny(blur, 50, 150)  # Aumente para (50, 200) para mais sensibilidade
```

### 3. Hough (detecção de linhas)
```python
linhas = cv2.HoughLinesP(
    roi,
    rho=2,
    theta=np.pi/180,
    threshold=50,           # Aumente para 100 se houver muitas linhas falsas
    minLineLength=40,       # Comprimento mínimo da linha
    maxLineGap=100         # Gap máximo entre segmentos
)
```

### 4. ROI (região de interesse)
Edite a função `criar_roi()` para ajustar a área de detecção:
```python
vertices = np.array([
    [
        (largura * 0.1, altura),      # Canto inferior esquerdo
        (largura * 0.4, altura * 0.6),  # Topo esquerdo
        (largura * 0.6, altura * 0.6),  # Topo direito
        (largura * 0.9, altura)       # Canto inferior direito
    ]
], dtype=np.int32)
```

---

## Solução de Problemas

### ❌ Nenhum vídeo encontrado
- Verifique se os vídeos estão em `data/samples/`
- Formatos suportados: `.mp4`, `.avi`, `.mov`, `.mkv`

### ❌ Vídeo de saída não aparece
- Verifique se a pasta `outputs/videos/` foi criada
- Confirme que há espaço em disco suficiente
- Vídeos 4K levam bastante tempo!

### ⚠️ Processamento muito lento
- Redimensione os vídeos de entrada para resolução menor
- Ajuste o kernel do blur para `(3, 3)` em vez de `(5, 5)`
- Use `threshold=100` em Hough em vez de `50`

---

## Estrutura de Saída

Após o processamento:
```
outputs/
├── images/
│   └── resultado_deteccao.jpg  (imagem de teste)
└── videos/
    ├── processado_test_video1.mp4
    ├── processado_test_video2.mp4
    └── processado_test_video3.mp4
```

---

## Próximos Passos

✅ Processar vídeos reais
✅ Comparar diferentes parâmetros
✅ Testar em vídeos de estradas reais
✅ Medir taxa de acerto da detecção
