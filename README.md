# Heparina no AVC isquêmico agudo: a dose importa mais do que o paciente

**Replicação de ensaio clínico | Inferência causal | Modelagem de risco | Dados abertos**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-366E82)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)

> **Projeto de estudo.** Reanálise de dados públicos e anonimizados de um ensaio clínico encerrado em 1996, feita para fins educacionais e de portfólio. **Não é orientação clínica** e não deve ser usada para decidir o tratamento de nenhum paciente.

## 1. Resumo executivo

Depois de um AVC isquêmico, o médico precisa decidir se dá um anticoagulante. O remédio reduz o risco de um novo entupimento, mas aumenta o risco de sangramento, inclusive dentro do cérebro. A pergunta natural é: **dá para identificar quem se beneficia?**

Essa pergunta já tem resposta. Em 2013, Whiteley e colegas publicaram na *Lancet Neurology* uma meta-análise com dados individuais de cinco ensaios clínicos e concluíram que **não**: nenhum perfil de paciente obteve benefício líquido com heparina.

Este projeto faz três coisas:

1. **Replica** o método de 2013 na porção do estudo que é pública, o *International Stroke Trial*. O artigo original disse apenas que os resultados para esse estudo isolado eram "semelhantes", sem publicar números. Aqui eles aparecem.
2. **Confirma** a conclusão deles: não há grupo que se beneficie.
3. **Preenche a lacuna que eles deixaram.** O artigo fez análises por dose, mas não publicou nenhum número, não definiu o corte entre as doses e não testou interação entre dose e risco. É exatamente aí que está o achado novo deste trabalho.

| Indicador | Resultado |
|---|---:|
| Pacientes analisados | 18.836 |
| Hospitais · países | 466 · 36 |
| Eventos hemorrágicos em 14 dias | 285 |
| Replicação do artigo de 2013 | N, eventos e AUC reproduzidos |

**O achado principal:** comparando as duas doses de heparina que foram sorteadas dentro do mesmo ensaio, o excesso de hemorragia cerebral da dose média sobre a dose baixa vai de **1,7 por mil** nos pacientes de menor risco a **22,7 por mil** nos de maior risco. A dose baixa, sozinha, não aumentou a hemorragia em nenhuma faixa. E a dose média não comprou nenhum benefício extra contra novos AVCs isquêmicos.

<p align="center">
  <img src="resultados/fig_dose_por_risco.png" alt="Excesso de hemorragia por quartil de risco previsto, em cada dose de heparina" width="880">
</p>

## Sumário

- [1. Resumo executivo](#1-resumo-executivo)
- [2. A pergunta clínica](#2-a-pergunta-clínica)
- [3. Os dados](#3-os-dados)
- [4. Antes de analisar: o que estava errado nos dados](#4-antes-de-analisar-o-que-estava-errado-nos-dados)
- [5. Replicação: o método de 2013 aplicado ao IST](#5-replicação-o-método-de-2013-aplicado-ao-ist)
- [6. Confirmação: não existe grupo que se beneficie](#6-confirmação-não-existe-grupo-que-se-beneficie)
- [7. A lacuna: a dose](#7-a-lacuna-a-dose)
- [8. O achado principal](#8-o-achado-principal)
- [9. A ressalva honesta: risco absoluto e risco relativo](#9-a-ressalva-honesta-risco-absoluto-e-risco-relativo)
- [10. O que dá e o que não dá para prever](#10-o-que-dá-e-o-que-não-dá-para-prever)
- [11. Módulo de imagem: um resultado negativo](#11-módulo-de-imagem-um-resultado-negativo)
- [12. Decisões de método](#12-decisões-de-método)
- [13. Reprodutibilidade](#13-reprodutibilidade)
- [14. Limitações](#14-limitações)
- [15. Referências](#15-referências)

---

## 2. A pergunta clínica

O AVC é a segunda maior causa de morte no mundo. No tipo isquêmico, um coágulo bloqueia uma artéria do cérebro. Cerca de um em cada quatro eventos é uma recorrência, e evitar o segundo AVC é parte central do tratamento.

A heparina é um anticoagulante: ela dificulta a formação de coágulos. O problema é que o mesmo mecanismo que evita o entupimento facilita o sangramento. Em um cérebro recém-lesionado, isso pode significar uma hemorragia.

Esse é um clássico problema de **balanço de riscos**, e a pergunta de ciência de dados é direta:

| Pergunta | O que ela exige |
|---|---|
| Dá para prever quem terá novo AVC? | Modelo de risco trombótico |
| Dá para prever quem vai sangrar? | Modelo de risco hemorrágico |
| O benefício da heparina muda conforme o perfil? | Interação entre tratamento e risco |
| **A dose muda essa conta?** | **Comparação entre doses sorteadas** |

As três primeiras perguntas foram respondidas em 2013. A quarta ficou em aberto.

## 3. Os dados

**International Stroke Trial (IST)**: um dos maiores ensaios clínicos já feitos em AVC agudo. Os dados individuais são públicos, anonimizados e licenciados pela Universidade de Edimburgo.

| Característica | Valor |
|---|---|
| Pacientes | 19.435 |
| Hospitais · países | 466 · 36 |
| Período | 1991 a 1996 |
| Desenho | Fatorial: aspirina (sim/não) × heparina (nenhuma / 5.000 UI / 12.500 UI, duas vezes ao dia) |
| Seguimento | 14 dias e 6 meses, 99% completo |
| Tamanho do arquivo | 4,6 MB |

O ponto decisivo é que **o tratamento foi sorteado**. Em dados observacionais, o paciente mais grave costuma receber o remédio mais forte, o que contamina qualquer comparação. Aqui, o sorteio elimina esse viés, inclusive na comparação entre as duas doses, que é o centro deste trabalho.

Um segundo conjunto, o **ISLES'24** (149 pacientes, tomografias e máscaras 3D), foi usado em um módulo separado, descrito na [seção 11](#11-módulo-de-imagem-um-resultado-negativo).

## 4. Antes de analisar: o que estava errado nos dados

Nenhum paciente foi descartado por "sujeira". Os problemas encontrados foram de codificação, e cada decisão está registrada em [`src/limpeza.py`](src/limpeza.py).

| Problema | Impacto | Tratamento |
|---|---:|---|
| Datas gravadas em polonês (`sty-91`, `paź-95`) | 19.435 | Convertidas para data |
| `RVISINF='N'` mistura "tomografia sem infarto" com "não fez tomografia" | 6.410 | Separados em três categorias |
| Fase piloto não coletou fibrilação atrial nem aspirina prévia | 984 | Categoria `desconhecido`, em vez de supor "não" |
| Dose `H` da fase piloto é a mesma dose `M` do estudo principal | 245 | Unificadas |
| Desfecho de 6 meses ausente | 150 | Excluídos apenas dessa análise |

O terceiro item é o mais importante do ponto de vista analítico. Tratar "não fez o exame" como "o exame foi normal" é um erro silencioso: cria um grupo falso de pacientes aparentemente saudáveis que, na verdade, são apenas pacientes não examinados.

**Regra de ouro adotada:** nos modelos de risco só entram variáveis conhecidas **na admissão**, mais o tratamento sorteado. Nada que só se saiba depois.

## 5. Replicação: o método de 2013 aplicado ao IST

O artigo original desenvolveu dois modelos de risco no IST e os validou nos outros quatro ensaios. Para o IST isolado, afirmou que os resultados eram "semelhantes", sem publicar números.

Antes de rodar qualquer coisa, defini o **critério de sucesso da replicação**: bater o número de pacientes, a contagem de eventos hemorrágicos e a AUC do modelo hemorrágico.

| Item | Este projeto | Artigo de 2013 |
|---|---:|---:|
| Pacientes | **18.836** | **18.836** |
| Eventos hemorrágicos em 14 dias | **285** | **285** |
| AUC do modelo hemorrágico | **0,62** | **0,61** |
| Eventos trombóticos em 14 dias | 537 | 1.141 |
| AUC do modelo trombótico | 0,55 | 0,60 |

Os três critérios definidos antes foram atingidos, inclusive de forma exata nos dois primeiros. O número de pacientes bate porque a regra de inclusão foi deduzida corretamente: excluir quem teve diagnóstico final de AVC hemorrágico (19.435 - 599 = 18.836).

**O composto trombótico não bate, e isso é esperado.** O artigo inclui infarto do miocárdio nesse desfecho, e a coluna `MI14` consta do dicionário do IST mas **não existe no CSV público**. Com um desfecho incompleto, o modelo trombótico necessariamente discrimina pior. Essa limitação é declarada em vez de maquiada, e é a razão pela qual as conclusões deste trabalho se apoiam no lado hemorrágico, que reproduziu com exatidão.

## 6. Confirmação: não existe grupo que se beneficie

O teste central de 2013 divide os pacientes em 16 grupos, cruzando quartis de risco trombótico com quartis de risco hemorrágico. Em cada grupo, mede-se quanto a heparina muda o risco de morte ou dependência.

<p align="center">
  <img src="resultados/fig_replicacao_grade.png" alt="Grade 4x4 de diferença de risco de morte ou dependência" width="520">
</p>

Não há padrão. Os valores oscilam em torno de zero sem direção, e nenhum grupo mostra benefício consistente. O teste formal de interação entre `(risco trombótico - risco hemorrágico)` e heparina deu **p = 0,060**, sem significância.

**A conclusão de 2013 se sustenta nos dados do IST:** não dá para escolher quem se beneficia da heparina olhando apenas para o balanço entre risco de trombose e risco de sangramento.

Mas essa análise mistura as duas doses em um único grupo "heparina".

## 7. A lacuna: a dose

Lendo o artigo com atenção, a lacuna fica explícita. Sobre a dose, o texto diz apenas:

- Que a análise foi repetida comparando "heparinas em dose baixa" e "em dose alta" contra o controle.
- Que os resultados foram **"semelhantes"**.

E só. Não há tabela por dose, não há número por dose, **não há definição de qual braço de cada ensaio conta como dose baixa ou alta**, e não há nenhum teste de interação entre dose e risco.

O IST é o lugar ideal para preencher isso, porque as duas doses foram sorteadas dentro do mesmo ensaio, no mesmo protocolo, nos mesmos hospitais:

| Braço | Dose | Pacientes |
|---|---|---:|
| Nenhuma heparina | sem dose | 9.429 |
| Dose baixa | 5.000 UI, 2x ao dia | 4.704 |
| Dose média | 12.500 UI, 2x ao dia | 4.703 |

Comparar dose média com dose baixa é, portanto, uma **comparação randomizada legítima**, e não uma comparação observacional entre quem recebeu mais e quem recebeu menos remédio.

## 8. O achado principal

Os pacientes foram ordenados pelo risco hemorrágico previsto pelo modelo replicado e divididos em quartis. O risco é sempre previsto **fora da amostra**, agrupando por hospital, de modo que nenhum paciente ajuda a prever a si mesmo nem aos colegas do próprio hospital.

**Dose média contra dose baixa**, ambas sorteadas. Eventos a mais por mil pacientes, com intervalo de 95% obtido por reamostragem de hospitais:

| Quartil de risco | Hemorragia cerebral | Hemorragia grave (qualquer local) |
|---|---:|---:|
| 1 (menor risco) | +1,7 (-2,8 a 6,8) | +9,5 (2,1 a 18,2) |
| 2 | +8,1 (1,1 a 15,2) | +24,4 (13,4 a 35,4) |
| 3 | +9,3 (0,4 a 18,9) | +28,0 (16,1 a 41,4) |
| 4 (maior risco) | **+22,7 (12,3 a 32,7)** | **+35,1 (21,5 a 49,5)** |
| **Diferença 4 - 1** | **+20,9 (10,6 a 31,2)** | **+25,6 (9,9 a 41,0)** |

A diferença entre o primeiro e o último quartil é estatisticamente significativa nos dois desfechos. No grupo de maior risco, isso equivale a cerca de **uma hemorragia cerebral extra a cada 44 pacientes** que recebem a dose média em vez da baixa.

**A dose baixa não mostra esse padrão.** Comparada a não usar heparina, ela ficou plana e compatível com zero em todas as faixas (diferença entre quartis 4 e 1: -1,4 por mil, de -8,0 a 5,2).

E a dose média **não compra nada em troca**. Contra novos AVCs isquêmicos, o benefício aparece justamente na dose baixa e nos pacientes de menor risco (-15,9 e -13,8 por mil nos dois primeiros quartis), enquanto a dose média não reduz AVC isquêmico em nenhuma faixa.

**Em uma frase:** a dose baixa entrega o benefício sem o dano; a dose média entrega um dano que cresce com o risco do paciente, sem benefício adicional.

## 9. A ressalva honesta: risco absoluto e risco relativo

O gradiente descrito acima está na **escala absoluta**, ou seja, eventos por mil pacientes. Na **escala relativa**, isto é, na razão de chances, a interação entre dose e risco **não é estatisticamente significativa** (p = 0,105 para hemorragia cerebral, dose média contra baixa).

Omitir isso seria desonesto, então vale explicar o que significa. As duas coisas são compatíveis: se o efeito relativo da dose média for aproximadamente constante, digamos multiplicar o risco por um fator fixo, então o excesso absoluto cresce automaticamente junto com o risco de base do paciente. Não é preciso haver modificação de efeito para que o dano absoluto seja muito maior em quem já parte de um risco alto.

**E é o risco absoluto que importa para decidir.** Um paciente não vive uma razão de chances; ele vive um evento ou a ausência dele. Esse é justamente o argumento a favor de estratificar por risco de base, mesmo quando o efeito relativo é constante.

A leitura correta, portanto, é: *o achado é um gradiente de dano absoluto bem estabelecido, compatível com um efeito relativo constante aplicado sobre riscos de base diferentes.* Não é a descoberta de um subgrupo biologicamente distinto.

## 10. O que dá e o que não dá para prever

Além da replicação, foram treinados modelos próprios com todas as variáveis disponíveis na admissão. A avaliação foi feita em **hospitais inteiros separados**, nunca vistos no treino, porque dividir pacientes do mesmo hospital entre treino e teste infla o resultado.

| O que prever | AUC (IC 95%) | Veredito |
|---|---:|---|
| Morte em 14 dias | 0,80 (0,78 a 0,82) | Funciona |
| Morte ou dependência em 6 meses | 0,79 (0,77 a 0,81) | Funciona |
| Hemorragia cerebral em 14 dias | 0,73 (0,69 a 0,76) | Funciona razoavelmente |
| **Novo AVC isquêmico em 14 dias** | **0,55 (0,50 a 0,59)** | **Não funciona** |

Dois pontos merecem destaque.

O modelo de 6 meses tem AUC de 0,79 contra 0,78 do escore que o próprio estudo trazia pronto, calculado nos mesmos pacientes. Ou seja: o ganho de usar aprendizado de máquina moderno sobre um escore clínico bem construído dos anos 90 foi **praticamente nulo**. É um resultado útil de registrar.

Já prever **recorrência** falhou de forma clara. O modelo não supera o simples chute da taxa média, e esse era o objetivo original do projeto. A informação disponível na admissão aparentemente não distingue quem terá um novo AVC isquêmico nos 14 dias seguintes. Foi esse fracasso que deslocou o trabalho para o lado hemorrágico, onde havia sinal.

Dez hipóteses foram registradas antes de serem testadas, com correção de Holm para múltiplas comparações e exigência de repetir a direção nos hospitais separados. Os resultados estão em [`resultados/hipoteses.csv`](resultados/hipoteses.csv).

## 11. Módulo de imagem: um resultado negativo

Hipótese testada: **o local exato da obstrução, em três dimensões, melhora a previsão da recuperação?**

Usando o ISLES'24, foram lidos os 149 pacientes direto da nuvem, baixando apenas as máscaras e os dados clínicos. As tomografias, 27 GB, nunca foram transferidas: o projeto inteiro ocupa poucas dezenas de MB.

| Modelo | AUC |
|---|---:|
| Só clínico (idade, sexo, gravidade) | 0,697 |
| Só local da obstrução | 0,495 |
| Clínico + local da obstrução | 0,690 |
| Clínico + tamanho da lesão | 0,767 |

**O local da obstrução não acrescenta nada** (ganho de -0,007, de -0,054 a 0,040). O que ajuda é o tamanho da lesão, mas ele só é medido na ressonância feita dias depois, então não serve para decidir na admissão.

Com 149 pacientes, um efeito pequeno pode ter passado despercebido. Ainda assim, o resultado é registrado como negativo, em vez de descartado. As visualizações 3D interativas são geradas pelo notebook 04. Os arquivos derivados por paciente não são redistribuídos aqui: o ISLES'24 tem licença CC BY-NC-SA, que exigiria aplicar a mesma licença a tudo que os acompanhe.

## 12. Decisões de método

| Decisão | Motivo |
|---|---|
| Validação agrupada por **hospital** | Pacientes do mesmo hospital se parecem; separá-los infla a AUC |
| Intervalos por **reamostragem de hospitais** | Respeita a estrutura em grupos dos dados |
| Hipóteses **registradas antes** + correção de Holm | Evita garimpar significância em dezenas de testes |
| Conjunto de teste usado **uma única vez** | Evita ajustar o modelo ao próprio teste |
| Risco previsto **fora da amostra** | O paciente não ajuda a prever a si mesmo |
| Modelos comparados **antes** de ver o teste | A escolha não é contaminada pelo resultado final |
| Efeitos sempre por **intenção de tratar** | Preserva o sorteio |

**Diferenças declaradas em relação ao artigo de 2013:** o IST não registra a escala NIHSS, e o artigo usou um algoritmo do estudo IST-3 que não foi publicado; aqui a gravidade é um índice próprio, somando nível de consciência, número de déficits e síndrome de circulação anterior total. Também não houve imputação múltipla: valores ausentes entram como categoria `desconhecido`.

## 13. Reprodutibilidade

```text
.
├── notebooks/
│   ├── 01_limpeza.ipynb                   # Limpeza e conferência
│   ├── 02_replicacao_whiteley_2013.ipynb  # Replicação do artigo
│   ├── 03_dose_e_risco.ipynb              # O achado principal
│   └── 04_modulo_imagem_isles.ipynb       # Resultado negativo (3D)
├── src/
│   ├── limpeza.py          # Tratamento do IST, com validações
│   ├── replicacao.py       # Método de Whiteley et al. 2013
│   ├── dose.py             # Dose × risco previsto
│   ├── treinar.py          # Modelos de risco próprios
│   ├── tratamento.py       # Efeito médio dos tratamentos
│   ├── hipoteses.py        # Dez hipóteses registradas
│   ├── robustez.py         # Tentativas de derrubar o achado
│   ├── heparina_risco.py   # Análise por faixa de risco
│   ├── extrair_imagem.py   # Leitura das máscaras do ISLES
│   ├── modelo_imagem.py    # Local da obstrução e visualização 3D
│   └── figuras.py          # Figuras deste documento
├── resultados/             # Métricas, tabelas e figuras
├── requirements.txt
├── LICENSE                 # MIT (código)
└── README.md
```

Os dois conjuntos são baixados pelos próprios notebooks, nada precisa ser obtido à mão.

**Rodar sem instalar nada.** Os quatro notebooks estão publicados no Kaggle e executam no
navegador, em CPU, sem placa de vídeo:

| Notebook | Kaggle |
|---|---|
| 01. Limpeza | [Limpeza do International Stroke Trial](https://www.kaggle.com/code/joaosgobero/avc-01-limpeza-do-international-stroke-trial) |
| 02. Replicação de Whiteley 2013 | [Replicando Whiteley 2013](https://www.kaggle.com/code/joaosgobero/avc-02-replicando-whiteley-2013) |
| 03. Dose e risco | [Dose de heparina e risco do paciente](https://www.kaggle.com/code/joaosgobero/avc-03-dose-de-heparina-e-risco-do-paciente) |
| 04. Módulo de imagem | [Local da obstrução em 3D](https://www.kaggle.com/code/joaosgobero/avc-04-local-da-obstrucao-em-3d) |

O servidor da Universidade de Edimburgo recusa downloads automatizados vindos de datacenter, o
que impede os notebooks de buscarem o arquivo direto da fonte. Por isso os três primeiros leem de
um [espelho no Kaggle](https://www.kaggle.com/datasets/joaosgobero/international-stroke-trial-ist),
publicado sob a mesma licença ODC-By e com a atribuição exigida. Quando o espelho não está
anexado, o código volta a tentar a fonte oficial.

```bash
python -m venv .venv
```

```bash
pip install -r requirements.txt
```

```bash
jupyter notebook
```

Execute os notebooks na ordem. O conjunto do IST tem 4,6 MB e o módulo de imagem lê o ISLES direto da nuvem, sem baixar as tomografias. Tudo roda em CPU, sem necessidade de placa de vídeo. Os notebooks também funcionam no Kaggle, bastando ligar a Internet nas configurações (o Kaggle
exige telefone verificado para liberar rede).

**Sobre reprodutibilidade:** os notebooks fixam `scikit-learn==1.10.0` e imprimem as versões que
usaram. Isso não é zelo excessivo. Rodando antes com a versão que o Kaggle traz por padrão, os
números estruturais saíram exatos, mas os que dependem de ajuste de modelo mudaram na terceira
casa: a AUC hemorrágica foi a 0,607 em vez de 0,618, e as estimativas de dose variaram até 12 por
mil. A conclusão não mudava, mas os valores publicados aqui precisam ser reproduzíveis. Com a
versão fixada, as 60 linhas da tabela de dose e todas as métricas da replicação saem idênticas às
deste documento.

## 14. Limitações

**Época dos dados.** O IST foi conduzido entre 1991 e 1996, antes da trombectomia mecânica e dos anticoagulantes orais diretos. Os números não descrevem o cuidado atual.

**Uma única fonte.** A replicação cobre apenas a porção pública da meta-análise original. Os outros quatro ensaios não têm dados individuais abertos, então não há validação externa.

**Desfecho trombótico incompleto.** Sem a coluna de infarto do miocárdio, esse lado da análise é mais fraco que o hemorrágico.

**Gravidade aproximada.** O índice usado no lugar do NIHSS não é equivalente ao do artigo original.

**A análise por dose é secundária.** Ela não era o desfecho primário do ensaio. Com quatro quartis e vários desfechos, parte do padrão pode ser variação aleatória, ainda que a diferença entre o primeiro e o último quartil permaneça significativa.

**Gradiente absoluto, não modificação de efeito.** Como detalhado na [seção 9](#9-a-ressalva-honesta-risco-absoluto-e-risco-relativo), na escala relativa a interação não é significativa.

**Riscos competitivos não modelados.** Quem morre nos primeiros dias não chega a ter uma recorrência registrada.

Nada aqui estabelece causalidade para um paciente específico, nem substitui diretriz clínica. A conclusão prática pertence à literatura médica, que já desaconselha o uso rotineiro de heparina no AVC isquêmico agudo.

## 15. Referências

**Dados**

- Sandercock P, Niewada M, Członkowska A. *International Stroke Trial database (version 2)*, 2011. University of Edinburgh. [doi.org/10.7488/ds/104](https://doi.org/10.7488/ds/104)
- Riedel EO, de la Rosa E, Baran TA, et al. *ISLES'24: A Real-World Longitudinal Multimodal Stroke Dataset*, 2024. [arXiv:2408.11142](https://arxiv.org/abs/2408.11142) · CC BY-NC-SA 4.0

**Literatura**

- Whiteley WN, Adams HP Jr, Bath PMW, et al. *Targeted use of heparin, heparinoids, or low-molecular-weight heparin to improve outcome after acute ischaemic stroke: an individual patient data meta-analysis of randomised controlled trials.* **Lancet Neurology** 2013;12(6):539-545. [PMC3671273](https://pmc.ncbi.nlm.nih.gov/articles/PMC3671273/)
- International Stroke Trial Collaborative Group. *The International Stroke Trial (IST): a randomised trial of aspirin, subcutaneous heparin, both, or neither among 19 435 patients with acute ischaemic stroke.* **The Lancet** 1997;349(9065):1569-1581.
- Wang X, Ouyang M, Yang J, et al. *Anticoagulants for acute ischaemic stroke.* **Cochrane Database of Systematic Reviews** 2021, CD000024.pub5.
