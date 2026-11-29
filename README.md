# Classificação de nascentes

Este repositório reúne os dados, notebooks e módulos Python usados para classificar imagens de nascentes em quatro níveis de conservação e avaliar os resultados com métodos de validação espacial.

## Classes

- Conservada
- Moderada
- Baixa
- Não Conservada

## Metodologia

O modelo em `model/models/convnext_swin.py` combina os extratores **ConvNeXt-Tiny** e **Swin-Tiny**, com pesos pré-treinados no ImageNet. Um mecanismo de *attention pooling* agrega as características espaciais de cada backbone. Na sequência, as representações são concatenadas e encaminhadas ao classificador.

As configurações padrão em `model/configs/config.py` definem imagens de 128 × 128 pixels, lotes de 32 imagens, semente aleatória 42 e até 50 épocas. Os backbones são pré-treinados e congelados por padrão. O treinamento usa pesos por classe e *early stopping*. O desempenho é medido por acurácia, precisão, revocação e F1-macro.

Os notebooks em `model/notebooks/` incluem validação cruzada estratificada e agrupada por UGRHI, validação LOGO, validação por blocos espaciais e validação espacial com buffer.

## Estrutura do projeto

```text
.
├── dataset/
│   ├── dados/                 # Amostras, UGRHIs e tabelas de origem
│   ├── dataset_ortofotos/     # Recortes baixados e visualizações
│   ├── dataset_final/         # Imagens revisadas por conjunto e classe
│   ├── revisao/               # CSVs de revisão dos rótulos
│   ├── resultados/            # Resultados das análises exploratórias
│   └── *.ipynb                # Notebooks de preparação e análise dos dados
├── model/
│   ├── checkpoints/           # Pesos dos modelos treinados
│   ├── configs/               # Configurações de dados e treinamento
│   ├── data/
│   │   ├── amostras/          # Shapefile com identificadores e grupos espaciais
│   │   └── dataset/           # Imagens de treino e teste organizadas por classe
│   ├── logs/                  # Registros de treinamento
│   ├── models/                # Arquitetura do modelo
│   ├── notebooks/             # Notebooks de treinamento e avaliação
│   ├── results/               # Métricas, gráficos e erros de classificação
│   └── utils/                 # Dataset, treinamento, avaliação e métricas
├── requirements.txt
└── README.md
```

## Instalação

Na raiz do repositório, instale as dependências com:

```bash
python -m pip install -r requirements.txt
```

## Dados do modelo

As imagens usadas pelo modelo ficam em `model/data/dataset/`, organizadas em `treino/` e `teste/`, cada uma com subpastas para as quatro classes. O arquivo `model/data/amostras/amostra_final.shp` contém os campos `fid`, `ugrhi_id` e `ugrhi_nome`, usados para relacionar as imagens aos grupos espaciais.

## Resultado do teste final

As métricas do teste final estão em `model/results/final/test/metrics.csv`:

| Métrica | Resultado |
|---|---:|
| Acurácia | 0,700 |
| Precisão macro | 0,689 |
| Revocação macro | 0,704 |
| F1-macro | 0,695 |

O conjunto de teste contém 417 imagens.
