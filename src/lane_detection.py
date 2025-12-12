"""
Detecção de Faixas - Script de Processamento
Converte o tutorial do notebook em um script executável
Suporta processamento de imagens e vídeos
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

print("✓ Bibliotecas importadas com sucesso!")
print(f"OpenCV versão: {cv2.__version__}")
print(f"NumPy versão: {np.__version__}")

# ============================================
# CLASSE DE SUAVIZAÇÃO TEMPORAL
# ============================================

class SuavizadorLinhas:
    """
    Implementa suavização temporal usando média móvel.
    Mantém histórico das últimas N linhas detectadas e calcula a média.
    """
    
    def __init__(self, tamanho_janela=5):
        """
        Inicializa o suavizador.
        
        Args:
            tamanho_janela (int): Número de frames anteriores a usar na média.
                                 Maior = mais suave mas menos responsivo
                                 Menor = mais responsivo mas mais tremido
        """
        self.tamanho_janela = tamanho_janela
        self.historico_esq = []  # Lista de linhas esquerda detectadas
        self.historico_dir = []  # Lista de linhas direita detectadas
        self.ultima_esq = None   # Última linha válida (fallback)
        self.ultima_dir = None   # Última linha válida (fallback)
    
    def suavizar(self, linha_esq, linha_dir):
        """
        Aplica suavização temporal nas linhas.
        
        Args:
            linha_esq (tuple): Linha esquerda (x1, y1, x2, y2) ou None
            linha_dir (tuple): Linha direita (x1, y1, x2, y2) ou None
        
        Returns:
            tuple: (linha_esq_suavizada, linha_dir_suavizada)
        """
        # Se detectou linha esquerda, adiciona ao histórico
        if linha_esq is not None:
            self.historico_esq.append(linha_esq)
            self.ultima_esq = linha_esq  # Atualiza fallback
        
        # Se detectou linha direita, adiciona ao histórico
        if linha_dir is not None:
            self.historico_dir.append(linha_dir)
            self.ultima_dir = linha_dir  # Atualiza fallback
        
        # Manter tamanho máximo do histórico
        if len(self.historico_esq) > self.tamanho_janela:
            self.historico_esq.pop(0)  # Remove a mais antiga
        
        if len(self.historico_dir) > self.tamanho_janela:
            self.historico_dir.pop(0)  # Remove a mais antiga
        
        # Calcular média das linhas no histórico
        linha_esq_suavizada = self._calcular_media_linhas(self.historico_esq)
        linha_dir_suavizada = self._calcular_media_linhas(self.historico_dir)
        
        # Se não temos suavização (histórico vazio), usar última válida
        if linha_esq_suavizada is None:
            linha_esq_suavizada = self.ultima_esq
        
        if linha_dir_suavizada is None:
            linha_dir_suavizada = self.ultima_dir
        
        return linha_esq_suavizada, linha_dir_suavizada
    
    def _calcular_media_linhas(self, historico):
        """
        Calcula a linha média a partir de um histórico.
        
        Args:
            historico (list): Lista de linhas (x1, y1, x2, y2)
        
        Returns:
            tuple: Linha média ou None se histórico vazio
        """
        if len(historico) == 0:
            return None
        
        # Extrai coordenadas
        x1_coords = [linha[0] for linha in historico]
        y1_coords = [linha[1] for linha in historico]
        x2_coords = [linha[2] for linha in historico]
        y2_coords = [linha[3] for linha in historico]
        
        # Calcula média de cada coordenada
        x1_media = int(np.mean(x1_coords))
        y1_media = int(np.mean(y1_coords))
        x2_media = int(np.mean(x2_coords))
        y2_media = int(np.mean(y2_coords))
        
        return (x1_media, y1_media, x2_media, y2_media)

# ============================================
# FUNÇÕES PRINCIPAIS
# ============================================

def criar_estrada_teste():
    """Cria uma imagem simulando uma estrada com faixas"""
    altura, largura = 400, 600
    img = np.zeros((altura, largura, 3), dtype=np.uint8)
    img[:] = (55, 72, 55)  # Cinza escuro (asfalto)
    
    # LINHA 1: Borda esquerda
    cv2.line(img, (80, 400), (180, 200), (255, 255, 255), 10)
    
    # SEPARADOR 1: Entre faixa 1 e faixa 2 (tracejado amarelo)
    for y in range(400, 200, -40):
        x_centro = 200 + (400 - y) / 2
        cv2.line(img, (int(x_centro), y), (int(x_centro), y-20), (0, 255, 255), 5)
    
    # SEPARADOR 2: Entre faixa 2 e faixa 3 (tracejado amarelo)
    for y in range(400, 200, -40):
        x_centro = 370 - (300 - y) / 2
        cv2.line(img, (int(x_centro), y), (int(x_centro), y-20), (0, 255, 255), 5)
    
    # LINHA 3: Borda direita
    cv2.line(img, (520, 400), (420, 200), (255, 255, 255), 10)
    
    return img


def converter_cinza(imagem):
    """Converte imagem BGR para escala de cinza"""
    return cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)


def aplicar_blur(imagem, kernel_size=5):
    """Aplica filtro Gaussiano para reduzir ruído"""
    return cv2.GaussianBlur(imagem, (kernel_size, kernel_size), 0)


def detectar_bordas(imagem, threshold_baixo=50, threshold_alto=150):
    """Detecta bordas usando algoritmo Canny"""
    return cv2.Canny(imagem, threshold_baixo, threshold_alto)


def criar_roi(imagem):
    """Cria máscara triangular otimizada para focar na estrada"""
    altura, largura = imagem.shape[:2]
    
    # ROI otimizada: foca apenas na área da estrada (parte inferior)
    # Varia conforme a altura para diferentes resoluções de vídeo
    vertices = np.array([
        [
            (largura * 0.0, altura),           # Canto inferior esquerdo
            (largura * 0.35, altura * 0.55),   # Topo esquerdo
            (largura * 0.65, altura * 0.55),   # Topo direito
            (largura * 1.0, altura)            # Canto inferior direito
        ]
    ], dtype=np.int32)
    
    return vertices


def aplicar_roi(imagem, vertices):
    """Aplica máscara na imagem, mantendo só a ROI"""
    mascara = np.zeros_like(imagem)
    cv2.fillPoly(mascara, vertices, 255)
    imagem_mascarada = cv2.bitwise_and(imagem, mascara)
    
    return imagem_mascarada, mascara


def detectar_linhas_hough(imagem, rho=2, theta=np.pi/180, 
                          threshold=50, min_line_len=40, max_line_gap=100):
    """Detecta linhas usando Transformada de Hough"""
    linhas = cv2.HoughLinesP(
        imagem,
        rho=rho,
        theta=theta,
        threshold=threshold,
        minLineLength=min_line_len,
        maxLineGap=max_line_gap
    )
    return linhas


def separar_linhas_esquerda_direita(linhas, imagem_shape):
    """Separa linhas em esquerda e direita com filtragem rigorosa"""
    linhas_esquerda = []
    linhas_direita = []
    
    if linhas is None:
        return None, None
    
    altura, largura = imagem_shape[:2]
    meio = largura / 2
    
    for linha in linhas:
        x1, y1, x2, y2 = linha[0]
        
        if x2 == x1:
            continue
        
        slope = (y2 - y1) / (x2 - x1)
        
        # Filtrar linhas por inclinação (apenas linhas com boa inclinação)
        # 0.5 a 2.5 = bom ângulo para faixas de estrada
        if abs(slope) < 0.5 or abs(slope) > 2.5:
            continue
        
        # Filtrar linhas muito curtas
        comprimento = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
        if comprimento < 20:
            continue
        
        # Linha esquerda: inclinação negativa, lado esquerdo
        if slope < -0.5 and x1 < meio and x2 < meio:
            linhas_esquerda.append(linha[0])
        # Linha direita: inclinação positiva, lado direito
        elif slope > 0.5 and x1 > meio and x2 > meio:
            linhas_direita.append(linha[0])
    
    return linhas_esquerda, linhas_direita


def calcular_linha_media(linhas, imagem_shape):
    """Calcula linha média a partir de múltiplas linhas"""
    if not linhas or len(linhas) == 0:
        return None
    
    altura, largura = imagem_shape[:2]
    
    x_coords = []
    y_coords = []
    
    for linha in linhas:
        x1, y1, x2, y2 = linha
        x_coords.extend([x1, x2])
        y_coords.extend([y1, y2])
    
    if len(x_coords) < 2:
        return None
    
    poly = np.polyfit(x_coords, y_coords, 1)
    slope, intercept = poly
    
    y1 = altura
    y2 = int(altura * 0.6)
    
    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    
    return (x1, y1, x2, y2)


# Variáveis globais para suavização temporal entre frames
linha_esq_anterior = None
linha_dir_anterior = None


def suavizar_linha(linha_atual, linha_anterior, alpha=0.6):
    """
    Suaviza a linha usando a linha anterior (filtro IIR)
    Reduz tremulação entre frames
    
    alpha: peso da linha atual (0.0-1.0)
           - Alto (0.8): responsivo mas tremula
           - Baixo (0.3): estável mas defasado
    """
    if linha_atual is None:
        return linha_anterior
    if linha_anterior is None:
        return linha_atual
    
    # Interpolação linear entre as linhas
    x1 = int(linha_anterior[0] * (1 - alpha) + linha_atual[0] * alpha)
    y1 = int(linha_anterior[1] * (1 - alpha) + linha_atual[1] * alpha)
    x2 = int(linha_anterior[2] * (1 - alpha) + linha_atual[2] * alpha)
    y2 = int(linha_anterior[3] * (1 - alpha) + linha_atual[3] * alpha)
    
    return (x1, y1, x2, y2)

suavizador_global = None

def processar_frame(frame):
    """Pipeline completo de detecção de faixas com filtragem otimizada"""
    global suavizador_global
    
    # 1. Converter para cinza
    cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # 2. Aplicar blur MAIOR para reduzir ruído (kernel 7x7)
    blur = cv2.GaussianBlur(cinza, (7, 7), 0)
    
    # 3. Detectar bordas com thresholds MAIS ALTOS (menos sensível a ruído)
    # Aumentado de (50, 150) para (80, 200) para filtrar ruído
    bordas = cv2.Canny(blur, 80, 200)
    
    # 4. Aplicar ROI otimizada
    vertices = criar_roi(bordas)
    roi, _ = aplicar_roi(bordas, vertices)
    
    # 5. Detectar linhas com parâmetros MAIS RIGOROSOS
    # threshold: aumentado de 50 para 80 (menos linhas falsas)
    # minLineLength: aumentado de 40 para 50 (ignora linhas muito curtas)
    # maxLineGap: mantido em 100 (permite gaps pequenos)
    linhas = cv2.HoughLinesP(
        roi,
        rho=2,
        theta=np.pi/180,
        threshold=80,           # Aumentado (filtro mais rigoroso)
        minLineLength=50,       # Aumentado (linhas mais longas)
        maxLineGap=100
    )
    
    # 6. Separar e otimizar linhas com filtragem rigorosa
    linhas_esq, linhas_dir = separar_linhas_esquerda_direita(linhas, frame.shape)
    linha_esq = calcular_linha_media(linhas_esq, frame.shape)
    linha_dir = calcular_linha_media(linhas_dir, frame.shape)
    
    # 7. Aplicar suavização temporal (reduz tremulação entre frames)
    if suavizador_global is not None:
        linha_esq, linha_dir = suavizador_global.suavizar(linha_esq, linha_dir)

    # Guardar para próximo frame
    linha_esq_anterior = linha_esq
    linha_dir_anterior = linha_dir
    
    # 8. Desenhar linhas no frame original
    resultado = frame.copy()
    
    if linha_esq:
        cv2.line(resultado, (linha_esq[0], linha_esq[1]),
                (linha_esq[2], linha_esq[3]), (0, 0, 255), 8)
    
    if linha_dir:
        cv2.line(resultado, (linha_dir[0], linha_dir[1]),
                (linha_dir[2], linha_dir[3]), (0, 0, 255), 8)
    
    return resultado


# ============================================
# PROCESSAMENTO DE VÍDEOS
# ============================================

def processar_video(caminho_entrada, caminho_saida):
    """
    Processa um vídeo frame por frame e salva resultado
    
    Args:
        caminho_entrada: Path do vídeo de entrada
        caminho_saida: Path do vídeo de saída
    """
    print(f"\n📹 Processando vídeo: {caminho_entrada}")
    print("-" * 60)
    
    # Abrir vídeo de entrada
    cap = cv2.VideoCapture(caminho_entrada)
    
    if not cap.isOpened():
        print(f"❌ Erro ao abrir vídeo: {caminho_entrada}")
        return False
    
    # Obter propriedades do vídeo
    fps = cap.get(cv2.CAP_PROP_FPS)
    largura = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    altura = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"   Resolução: {largura}x{altura}")
    print(f"   FPS: {fps}")
    print(f"   Total de frames: {total_frames}")
    
    # Criar writer para vídeo de saída
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(caminho_saida, fourcc, fps, (largura, altura))
    
    if not out.isOpened():
        print(f"❌ Erro ao criar vídeo de saída: {caminho_saida}")
        cap.release()
        return False
    
    #Inicializar suavizador global
    global suavizador_global
    suavizador_global = SuavizadorLinhas(tamanho_janela=5)

    # Processar frames
    frame_count = 0
    print(f"\n   Processando frames...")

    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # Processar frame
        frame_processado = processar_frame(frame)
        
        # Escrever frame no vídeo de saída
        out.write(frame_processado)
        
        frame_count += 1
        
        # Mostrar progresso a cada 30 frames
        if frame_count % 30 == 0:
            progresso = (frame_count / total_frames) * 100
            print(f"   ✓ {frame_count}/{total_frames} frames ({progresso:.1f}%)")
    
    # Liberar recursos
    cap.release()
    out.release()
    
    print(f"\n   ✓ Vídeo processado com sucesso!")
    print(f"   📁 Salvo em: {caminho_saida}")
    
    return True


def processar_todos_videos(apenas_primeiro=False):
    """
    Processa todos os vídeos da pasta data/samples/
    
    Args:
        apenas_primeiro: Se True, processa apenas o primeiro vídeo
    """
    pasta_entrada = "data/samples"
    pasta_saida = "outputs/videos"
    
    # Criar pasta de saída se não existir
    os.makedirs(pasta_saida, exist_ok=True)
    
    # Listar vídeos
    extensoes = ['.mp4', '.avi', '.mov', '.mkv']
    videos = []
    
    for arquivo in os.listdir(pasta_entrada):
        if any(arquivo.lower().endswith(ext) for ext in extensoes):
            videos.append(arquivo)
    
    if not videos:
        print("❌ Nenhum vídeo encontrado em data/samples/")
        return
    
    print("\n" + "=" * 60)
    print(f"🎬 PROCESSAMENTO DE VÍDEOS")
    print("=" * 60)
    print(f"\n📂 Encontrados {len(videos)} vídeo(s):\n")
    
    for i, video in enumerate(videos, 1):
        print(f"   {i}. {video}")
    
    if apenas_primeiro:
        print(f"\n⚠️  Processando apenas o primeiro vídeo!")
        videos = videos[:1]  # Pega apenas o primeiro
    
    print("\n" + "-" * 60)
    
    # Processar cada vídeo
    for video in videos:
        caminho_entrada = os.path.join(pasta_entrada, video)
        nome_saida = f"processado_{Path(video).stem}.mp4"
        caminho_saida = os.path.join(pasta_saida, nome_saida)
        
        sucesso = processar_video(caminho_entrada, caminho_saida)
        
        if not sucesso:
            print(f"⚠️  Erro ao processar: {video}")
    
    print("\n" + "=" * 60)
    print("🎉 PROCESSAMENTO DE VÍDEOS CONCLUÍDO!")
    print("=" * 60)


# ============================================
# EXECUÇÃO PRINCIPAL
# ============================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("DETECÇÃO DE FAIXAS - SCRIPT EXECUTÁVEL")
    print("=" * 60)
    print("\nEscolha o modo de processamento:")
    print("  1. Processar imagem de teste (padrão)")
    print("  2. Processar TODOS os vídeos da pasta data/samples/")
    print("  3. Processar APENAS o primeiro vídeo")
    print("=" * 60 + "\n")
    
    try:
        opcao = input("Digite a opção (1, 2 ou 3) [padrão: 1]: ").strip()
        if opcao == "2":
            processar_todos_videos(apenas_primeiro=False)
        elif opcao == "3":
            processar_todos_videos(apenas_primeiro=True)
        else:
            # Modo padrão: processar imagem de teste
            print("1. Criando imagem de teste...")
            img_teste = criar_estrada_teste()
            print("   ✓ Imagem criada!")
            print(f"   Dimensões: {img_teste.shape[0]}x{img_teste.shape[1]} pixels\n")
            
            # 2. Converter para cinza
            print("2. Convertendo para escala de cinza...")
            img_cinza = converter_cinza(img_teste)
            print("   ✓ Conversão concluída!\n")
            
            # 3. Aplicar blur
            print("3. Aplicando filtro Gaussiano (blur)...")
            img_blur = aplicar_blur(img_cinza, 5)
            print("   ✓ Blur aplicado!\n")
            
            # 4. Detectar bordas
            print("4. Detectando bordas com Canny...")
            img_bordas = detectar_bordas(img_blur, 50, 150)
            print(f"   ✓ Bordas detectadas!")
            print(f"   Pixels de borda: {np.sum(img_bordas == 255)}")
            print(f"   Proporção: {np.sum(img_bordas == 255) / img_bordas.size * 100:.2f}%\n")
            
            # 5. Aplicar ROI
            print("5. Aplicando Região de Interesse (ROI)...")
            vertices_roi = criar_roi(img_bordas)
            img_roi, mascara = aplicar_roi(img_bordas, vertices_roi)
            print("   ✓ ROI aplicada!")
            print(f"   Proporção: {np.sum(mascara == 255) / mascara.size * 100:.1f}%\n")
            
            # 6. Detectar linhas
            print("6. Detectando linhas com Transformada de Hough...")
            linhas = detectar_linhas_hough(img_roi)
            if linhas is not None:
                print(f"   ✓ {len(linhas)} linhas detectadas!\n")
            else:
                print("   ✗ Nenhuma linha detectada\n")
            
            # 7. Otimizar linhas
            print("7. Otimizando linhas...")
            linhas_esq, linhas_dir = separar_linhas_esquerda_direita(linhas, img_teste.shape)
            linha_esq_media = calcular_linha_media(linhas_esq, img_teste.shape)
            linha_dir_media = calcular_linha_media(linhas_dir, img_teste.shape)
            print("   ✓ Linhas otimizadas!")
            print(f"   Linhas esquerda: {len(linhas_esq) if linhas_esq else 0}")
            print(f"   Linhas direita: {len(linhas_dir) if linhas_dir else 0}\n")
            
            # 8. Processar frame com pipeline completo
            print("8. Executando pipeline completo...")
            resultado_final = processar_frame(img_teste)
            print("   ✓ Pipeline executado!\n")
            
            # 9. Salvar resultado
            print("9. Salvando resultado...")
            output_path = "outputs/images/resultado_deteccao.jpg"
            cv2.imwrite(output_path, resultado_final)
            print(f"   ✓ Imagem salva em: {output_path}\n")
            
            print("=" * 60)
            print("🎉 PROCESSAMENTO CONCLUÍDO COM SUCESSO!")
            print("=" * 60)
            print(f"\n📊 Resumo:")
            print(f"   - Imagem processada: {img_teste.shape[0]}x{img_teste.shape[1]}")
            print(f"   - Bordas detectadas: {np.sum(img_bordas == 255)} pixels")
            print(f"   - Linhas encontradas: {len(linhas) if linhas is not None else 0}")
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Processamento cancelado pelo usuário!")
    except Exception as e:
        print(f"\n❌ Erro durante o processamento: {e}")
        import traceback
        traceback.print_exc()
