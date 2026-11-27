# Roteiro de apresentação (3 a 5 minutos)

## Antes de começar (não conta no tempo)
1. Abra `cnn_demo.py` no VS Code com o interpretador **Python 3.12** (o que tem o TensorFlow instalado).
2. Rode as células das etapas **1, 2 e 8** (imports, MNIST e criação da CNN) e depois a do **treinamento (etapa 10)**.
   O treino leva de 20 segundos a 1 minuto. Depois dele, as etapas 11 a 15 já funcionam.
3. Use **Run Cell** em cada bloco `# %%`, uma célula por vez. No terminal (`python cnn_demo.py`) cada janela
   precisa ser fechada para a próxima aparecer, o que atrapalha o ritmo.
4. Deixe a figura da etapa 3 como a primeira a ser mostrada.

## Roteiro falado

| Tempo | Célula | O que falar |
|---|---|---|
| 0:00 | **Título** | "Hoje vou mostrar como uma CNN, ou Rede Neural Convolucional, 'enxerga' uma imagem. Primeiro faremos as contas na mão e depois veremos uma rede real aprendendo a reconhecer números escritos à mão." |
| 0:20 | **3. Imagem** | "Para o computador, isto não é um 7: é uma tabela de números de 0 a 255. Preto é 0 e branco é 255. A CNN trabalha em cima dessa matriz." |
| 0:40 | **4. Convolução manual** (figura de 4 passos e animação) | "Um filtro, ou *kernel*, é uma matriz pequena que desliza pela imagem. Em cada posição ele multiplica, soma, e o resultado vira um pixel do mapa de características. Este filtro detecta bordas horizontais: onde o valor passa de escuro, em cima, para claro, embaixo, o resultado é alto." |
| 1:20 | **5. Filtros** | "Cada filtro detecta um padrão diferente. Este destaca o traço horizontal do 7, este a haste vertical, este todas as bordas. Kernel diferente, característica diferente." |
| 1:50 | **6. ReLU** | "A ReLU zera tudo que é negativo: max(0, x). Ela guarda só o que o filtro encontrou e dá não-linearidade, que permite à rede aprender formas complexas." |
| 2:05 | **7. Pooling** | "O Max Pooling pega o maior valor de cada bloco 2×2. A imagem fica com metade do tamanho, mas o essencial permanece. A rede fica mais rápida e tolerante a pequenas variações." |
| 2:25 | **9. summary** (a etapa 8 já foi rodada antes) | "Agora a rede real: Conv → ReLU → Pooling, duas vezes, depois Flatten, Dense e a saída com 10 neurônios, um por dígito. São cerca de 27 mil parâmetros. A diferença é que os filtros ela aprende sozinha." |
| 2:50 | **11. Gráficos** (treino já feito) | "Em 5 épocas a acurácia de treino foi de cerca de 88% para 98%, e o erro caiu. Treino e validação andam juntos: ela está generalizando, e não decorando." |
| 3:10 | **12. Teste** | "Nas 10 mil imagens de teste, que a rede nunca viu, a acurácia ficou perto de 98%." |
| 3:20 | **13. Previsões** | "Aqui as previsões com a confiança. Em verde os acertos. Em vermelho os erros: mesmo com 98% de acerto, a CNN se engana em dígitos ambíguos." |
| 3:45 | **14–15. Filtros e Feature Maps** | "Estes são os filtros que a rede aprendeu sozinha; começaram aleatórios. Aqui vemos a imagem passando por eles e gerando os mapas: cada um mostra *onde* um padrão apareceu. Nas primeiras camadas são bordas e linhas; nas mais profundas, padrões mais abstratos. Essa é uma simplificação didática." |
| 4:30 | **16. Conclusão / fluxo** | "Resumindo: Imagem → Convolução → Feature Map → ReLU → Pooling → Convolução → Flatten → Dense → Classificação. A rede aprende os filtros ajustando os pesos para errar menos, e a classificação final é a maior probabilidade." |

Total: cerca de 5 minutos. Os números (accuracy e loss) variam um pouco a cada execução; diga "cerca de 98%" em vez de um valor exato.

## Dicas
- **Para encurtar (3 a 4 minutos):** pule a animação da etapa 4, a etapa 12 e os mapas da 2ª camada (item 15c).
- A animação da convolução só aparece com botão de play no Jupyter/notebook (`cnn_demo.ipynb`); no `.py` puro abre uma janela do Matplotlib.
- Se uma janela de gráfico ficar escondida atrás de outra, o script parece travado: procure na barra de tarefas.
- **Plano B:** o `cnn_demo.ipynb` já vem com todos os gráficos salvos. Se algo falhar na hora, abra-o e apresente por ele, sem precisar rodar nada.
- Perguntas prováveis:
  - *"Por que CNN e não uma rede comum?"* — Porque os mesmos filtros são reaproveitados na imagem toda (poucos parâmetros) e preservam a vizinhança dos pixels.
  - *"Como a rede aprende os filtros?"* — Eles começam com números aleatórios. A cada lote de imagens a rede mede o erro e ajusta os números para errar menos (*backpropagation*).
  - *"Para que serve o MNIST?"* — É um conjunto clássico de 70 mil dígitos escritos à mão, usado para ensinar e testar redes de reconhecimento de imagem.
