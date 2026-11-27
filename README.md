# Demonstração prática de CNN (Redes Neurais Convolucionais) com MNIST

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CaioAssmann03/cnn-demo-mnist/blob/main/cnn_demo.ipynb)

Trabalho de ADS sobre **CNN – Convolutional Neural Networks**. É uma demonstração visual em Python,
pensada para ser apresentada em **3 a 5 minutos** a pessoas sem conhecimento avançado de IA.
A prioridade é a **clareza didática**, não o desempenho.

## O que a demonstração mostra

Fluxo percorrido:

`Imagem → Convolução → Feature Map → ReLU → Pooling → (repete) → Flatten → Dense → Classificação`

1. **"Na mão" com NumPy:** a imagem como matriz de pixels, a convolução passo a passo (com animação),
   filtros diferentes (horizontal, vertical, Laplaciano, diagonal), ReLU e Max Pooling.
2. **Com uma CNN real (Keras):** `Conv(8) → ReLU → Pool → Conv(16) → ReLU → Pool → Flatten → Dense(64) → Dense(10)`,
   cerca de 27 mil parâmetros, treinada no MNIST (70 mil dígitos escritos à mão, 28×28 pixels).
3. **O que a rede aprendeu:** gráficos de accuracy/loss, previsões com confiança, erros, filtros
   aprendidos e feature maps de cada etapa.

Em CPU o treino (5 épocas) leva cerca de 1 minuto e chega a ~98% de acurácia no teste. Não precisa de GPU.

## Como executar

**Opção 1 – Google Colab (mais fácil):** clique no botão "Abrir no Colab" acima e use *Executar tudo*.

**Opção 2 – Computador local:**

```bash
pip install -r requirements.txt
python cnn_demo.py
```

Cada figura abre em uma janela do Matplotlib. Para uma apresentação, o melhor é abrir `cnn_demo.py` no
VS Code e usar *Run Cell* em cada bloco `# %%`, ou abrir `cnn_demo.ipynb` no Jupyter. Rode a célula de
treinamento (item 10) **antes** de apresentar.

Para só verificar se tudo roda, sem janelas:

```bash
MPLBACKEND=Agg python cnn_demo.py      # Linux/macOS
$env:MPLBACKEND="Agg"; python cnn_demo.py   # PowerShell
```

## Arquivos

| Arquivo | Função |
|---|---|
| `cnn_demo.py` | **Fonte da verdade.** Células `# %%` com código e explicações. |
| `cnn_demo.ipynb` | Notebook gerado a partir do `.py` (Jupyter e Colab), com as saídas já salvas. |
| `gerar_notebook.py` | Converte o `.py` em `.ipynb`. Com `--executar`, roda o notebook e salva as saídas. |
| `ROTEIRO_APRESENTACAO.md` | Roteiro falado de 3 a 5 minutos, célula por célula. |
| `requirements.txt` | Dependências para rodar a demonstração. |
| `requirements-dev.txt` | Dependências extras só para gerar o notebook. |

## Para quem for editar

Edite apenas o `cnn_demo.py` e regenere o notebook:

```bash
pip install -r requirements-dev.txt
python gerar_notebook.py              # só converte (sem saídas)
python gerar_notebook.py --executar   # converte, executa e salva os gráficos no notebook
```

## Licença

[MIT](LICENSE)
