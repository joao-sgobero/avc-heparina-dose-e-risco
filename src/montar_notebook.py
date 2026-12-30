"""Gera os notebooks a partir dos scripts de src/. Cada notebook e autossuficiente (roda no Kaggle)."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
META = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}
FIXAR = ('# A versao do scikit-learn muda o ajuste do modelo na 3a casa decimal.\n'
          '# Fixamos a mesma usada no desenvolvimento para os numeros serem reproduziveis.\n'
          '%pip install -q "scikit-learn==1.10.0"')
VERSOES = ('import sklearn, pandas, numpy, scipy\n'
           'print("sklearn", sklearn.__version__, "| pandas", pandas.__version__,\n'
           '      "| numpy", numpy.__version__, "| scipy", scipy.__version__)')
AVISO = ("> **Projeto de estudo.** Reanálise de dados públicos e anonimizados, para fins educacionais e de portfólio. "
         "Não é orientação clínica e não deve ser usado para decidir tratamento de nenhum paciente.")


def embutir(nome):
    return code(f"%%writefile src/{nome}\n" + Path(f"src/{nome}").read_text(encoding="utf-8"))


def preparo(extra=""):
    return code("from pathlib import Path\nimport sys\nfor p in ['src', 'dados', 'dados/brutos', 'resultados']:\n"
                "    Path(p).mkdir(parents=True, exist_ok=True)\nsys.path.insert(0, 'src')" + extra)


BAIXAR = code(
    "# Dados abertos: International Stroke Trial, Universidade de Edimburgo (DOI 10.7488/ds/104)\n"
    "import shutil\nimport urllib.request\nfrom pathlib import Path\n"
    "ALVO = Path('dados/brutos/IST_corrected.csv')\n"
    "ENTRADA = Path('/kaggle/input')\n"
    "if not ALVO.exists():\n"
    "    # no Kaggle o arquivo pode vir de um dataset anexado, o que dispensa Internet\n"
    "    anexado = next(ENTRADA.rglob('IST_corrected.csv'), None) if ENTRADA.exists() else None\n"
    "    if anexado:\n"
    "        shutil.copy(anexado, ALVO)\n"
    "    else:\n"
    "        import time\n"
    "        URL = ('https://datashare.ed.ac.uk/bitstreams/"
    "eca52b56-6d1b-47b3-814a-0b7089f8c870/download')\n"
    "        for tentativa in range(6):   # o servidor limita acessos simultaneos\n"
    "            try:\n"
    "                urllib.request.urlretrieve(URL, ALVO); break\n"
    "            except Exception as erro:\n"
    "                if tentativa == 5: raise\n"
    "                print('tentativa', tentativa + 1, 'falhou:', erro, '- repetindo')\n"
    "                time.sleep(15 * (tentativa + 1))\n"
    "print(ALVO.stat().st_size / 1e6, 'MB')")


def nb_01():
    return [md("# 01. Limpeza do International Stroke Trial\n\n"
               "19.435 pacientes com AVC isquêmico agudo, 466 hospitais, 36 países (1991-1996). "
               "Sorteados para aspirina, heparina, ambas ou nenhuma.\n\n" + AVISO),
            code(FIXAR), code(VERSOES), preparo(), BAIXAR,
            md("## Problemas encontrados nos dados brutos\n\n"
               "| Problema | Tratamento |\n|---|---|\n"
               "| Datas em polonês (`sty-91`) | Convertidas para data |\n"
               "| `RVISINF='N'` mistura *tomografia sem infarto* com *não fez tomografia* | Separados em três categorias |\n"
               "| Fase piloto (984) não coletou fibrilação atrial nem aspirina prévia | Categoria `desconhecido` |\n"
               "| Dose `H` do piloto é a mesma dose `M` | Unificadas |\n"
               "| 150 pacientes sem desfecho de 6 meses | Excluídos apenas dessa análise |"),
            embutir("compat.py"), embutir("limpeza.py"), code("!python src/limpeza.py"),
            md("## Conferência"),
            code("import pandas as pd\nd = pd.read_csv('dados/ist_limpo.csv')\n"
                 "print(d.shape)\nd[['reincidencia_14d','avc_hemorragico_14d','sangramento_grave_14d',"
                 "'morte_14d','morte_ou_dependencia_6m']].agg(['sum','mean']).T.round(4)")]


def nb_02():
    return [md("# 02. Replicação de Whiteley et al. (2013)\n\n"
               "Whiteley WN, Adams HP Jr, Bath PMW, et al. *Targeted use of heparin, heparinoids, or low-molecular-weight "
               "heparin to improve outcome after acute ischaemic stroke: an individual patient data meta-analysis of "
               "randomised controlled trials.* **Lancet Neurol** 2013;12(6):539-545.\n\n"
               "Eles juntaram cinco ensaios e perguntaram: dá para escolher quem se beneficia da heparina? "
               "Concluíram que não. Desenvolveram os modelos no IST e validaram nos outros quatro; "
               "para o IST sozinho disseram apenas *\"resultados semelhantes\"*, sem publicar números. "
               "Este notebook publica esses números.\n\n"
               "**Critério de sucesso da replicação, definido antes:** bater o N (18.836), a contagem de eventos "
               "hemorrágicos (285) e a AUC do modelo hemorrágico (0,61).\n\n" + AVISO),
            code(FIXAR), code(VERSOES), preparo(), BAIXAR, embutir("compat.py"), embutir("limpeza.py"), embutir("replicacao.py"),
            code("!python src/replicacao.py"),
            md("## Comparação com o artigo original"),
            code("import json\nimport pandas as pd\nr = json.load(open('resultados/replicacao.json'))\n"
                 "pd.DataFrame([\n"
                 "  dict(item='Pacientes', nosso=r['n'], artigo_2013=18836),\n"
                 "  dict(item='Eventos hemorrágicos', nosso=r['modelo_hemorragico']['eventos'], artigo_2013=285),\n"
                 "  dict(item='AUC modelo hemorrágico', nosso=r['modelo_hemorragico']['auc_fora_da_amostra'], artigo_2013=0.61),\n"
                 "  dict(item='Eventos trombóticos', nosso=r['modelo_trombotico']['eventos'], artigo_2013=1141),\n"
                 "  dict(item='AUC modelo trombótico', nosso=r['modelo_trombotico']['auc_fora_da_amostra'], artigo_2013=0.60),\n"
                 "]).set_index('item')"),
            md("O composto trombótico não bate porque o artigo inclui infarto do miocárdio e o CSV público do IST "
               "não traz a coluna `MI14`. O composto hemorrágico bate exatamente."),
            md("## A grade 4×4: não há grupo que se beneficie"),
            code("pd.read_csv('resultados/replicacao_grade_4x4.csv').pivot("
                 "index='q_trombotico', columns='q_hemorragico', values='dif_pp').round(1)"),
            code("print('Interação (risco trombótico menos risco hemorrágico) × heparina:', r['interacao_heparina'])")]


def nb_03():
    return [md("# 03. A camada que faltava: a dose\n\n"
               "O artigo de 2013 fez análises por dose, mas registrou apenas *\"resultados semelhantes\"*, "
               "sem publicar nenhum número, sem definir o corte entre dose baixa e alta e sem testar "
               "interação entre dose e risco.\n\n"
               "No IST as duas doses foram **sorteadas**, então a comparação entre elas é justa:\n\n"
               "- **Dose baixa:** 5.000 UI por via subcutânea, duas vezes ao dia\n"
               "- **Dose média:** 12.500 UI por via subcutânea, duas vezes ao dia\n\n"
               "**Pergunta:** o dano extra da dose média depende do risco hemorrágico do paciente?\n\n" + AVISO),
            code(FIXAR), code(VERSOES), preparo(), BAIXAR, embutir("compat.py"), embutir("limpeza.py"), embutir("replicacao.py"), embutir("dose.py"),
            code("!python src/replicacao.py"), code("!python src/dose.py"),
            md("## Resultado principal"),
            code("import pandas as pd\nd = pd.read_csv('resultados/dose_por_risco.csv')\n"
                 "d[d.desfecho.str.contains('hemorragia')].pivot_table("
                 "index=['comparacao','desfecho'], columns='quartil', values='dif_por_mil')"),
            md("## A ressalva honesta\n\n"
               "O crescimento está na **escala absoluta** (eventos por mil). Na escala relativa (razão de chances), "
               "a interação não é significativa. Ou seja: o efeito relativo da dose média é mais ou menos constante, "
               "e o que cresce é o risco de base do paciente.\n\n"
               "Isso não enfraquece o achado. Ele **reforça**. Para uma decisão de tratamento o que importa é o "
               "risco absoluto, e é justamente por isso que separar pacientes por risco de base faz diferença, "
               "mesmo sem modificação de efeito."),
            code("import json\nprint(json.dumps(json.load(open('resultados/dose_interacoes.json')), indent=1))"),
            embutir("figuras.py"),
            code("!python src/figuras.py"),
            code("from IPython.display import Image, display\n"
                 "display(Image('resultados/fig_dose_por_risco.png'))\n"
                 "display(Image('resultados/fig_replicacao_grade.png'))")]


def nb_04():
    return [md("# 04. Módulo de imagem: resultado negativo\n\n"
               "Testa se o **local da obstrução em 3D** melhora a previsão da recuperação. "
               "Usa o ISLES'24 (149 pacientes), lendo apenas as máscaras e os dados clínicos: "
               "as tomografias, 27 GB, não são baixadas.\n\n"
               "**No Kaggle: ligue a Internet em Settings. GPU não é necessária.** "
               "Se a sessão cair, rode de novo: ele continua de onde parou.\n\n"
               "Dados: Riedel et al., ISLES'24, CC BY-NC-SA 4.0.\n\n" + AVISO),
            code(FIXAR), code('%pip install -q pyarrow nibabel plotly huggingface_hub'),
            code(VERSOES), preparo(), embutir("compat.py"), embutir("extrair_imagem.py"), embutir("modelo_imagem.py"),
            md("## 1. Leitura dos 149 pacientes"), code("!python src/extrair_imagem.py"),
            md("## 2. O local da obstrução acrescenta alguma coisa?"), code("!python src/modelo_imagem.py"),
            code("import json\nimport pandas as pd\nr = json.load(open('resultados/metricas_imagem.json'))\n"
                 "pd.DataFrame({k: v for k, v in r.items() if isinstance(v, dict) and 'auc' in v}).T"),
            md("**Não acrescenta.** Clínico sozinho e clínico com o local da obstrução dão a mesma coisa. "
               "O que ajuda é o tamanho da lesão, mas ele só é medido dias depois, então não serve para decidir na admissão."),
            md("## 3. Visualização 3D"),
            code("import html\nfrom pathlib import Path\nfrom IPython.display import HTML, display\n"
                 "for f in ['obstrucao_3d.html', 'todas_obstrucoes_3d.html']:\n"
                 "    s = html.escape(Path('resultados', f).read_text(encoding='utf-8'))\n"
                 "    display(HTML(f'<iframe srcdoc=\"{s}\" width=\"100%\" height=\"600\" frameborder=\"0\"></iframe>'))")]


if __name__ == "__main__":
    Path("notebooks").mkdir(exist_ok=True)
    for nome, celulas in [("01_limpeza", nb_01()), ("02_replicacao_whiteley_2013", nb_02()),
                          ("03_dose_e_risco", nb_03()), ("04_modulo_imagem_isles", nb_04())]:
        nbf.write(nbf.v4.new_notebook(cells=celulas, metadata=META), f"notebooks/{nome}.ipynb")
        print(nome, "ok")
