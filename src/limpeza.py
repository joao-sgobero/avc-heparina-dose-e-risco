"""Limpeza do International Stroke Trial (IST). Gera dados/ist_limpo.csv."""
import numpy as np
import pandas as pd

BRUTO, LIMPO = "dados/brutos/IST_corrected.csv", "dados/ist_limpo.csv"
MESES = dict(sty=1, lut=2, mar=3, kwi=4, maj=5, cze=6, lip=7, sie=8, wrz=9, paz=10, lis=11, gru=12)
DEFICITS = dict(RDEF1="face", RDEF2="braco", RDEF3="perna", RDEF4="fala", RDEF5="visao",
                RDEF6="visuoespacial", RDEF7="tronco_cerebelo", RDEF8="outro")
NUMERICAS = ["idade", "pressao_sistolica", "horas_ate_entrada"]
CATEGORICAS = ["sexo", "consciencia", "acordou_com_sintomas", "fibrilacao_atrial", "tomografia",
               "heparina_previa", "aspirina_previa", "subtipo"] + [f"deficit_{v}" for v in DEFICITS.values()]
# So entra no modelo o que se sabe na ENTRADA do paciente (evita vazamento).
PREDITORES = NUMERICAS + CATEGORICAS
TRATAMENTOS = ["aspirina", "heparina_baixa", "heparina_media"]


def mes_polones(s):
    m, a = s.replace("ź", "z").split("-")
    return pd.Timestamp(1900 + int(a), MESES[m], 1)


def limpar(b):
    sn = lambda c: b[c].str.upper().map({"Y": "sim", "N": "nao", "C": "nao_avaliavel"}).fillna("desconhecido")
    d = pd.DataFrame({"hospital": b.HOSPNUM, "pais": b.COUNTRY, "mes_entrada": b.RDATE.map(mes_polones)})
    d["fase_piloto"] = b.RATRIAL.isna().astype(int)
    d["idade"], d["pressao_sistolica"], d["horas_ate_entrada"] = b.AGE, b.RSBP, b.RDELAY
    d["sexo"] = b.SEX
    d["consciencia"] = b.RCONSC.map({"F": "alerta", "D": "sonolento", "U": "inconsciente"})
    d["acordou_com_sintomas"] = sn("RSLEEP")
    d["fibrilacao_atrial"] = sn("RATRIAL")
    # RVISINF="N" mistura "TC normal" com "nao fez TC": separa os dois.
    d["tomografia"] = np.select([b.RVISINF.eq("Y"), b.RCT.eq("Y")], ["infarto_visivel", "sem_infarto_visivel"], "nao_fez")
    d["heparina_previa"], d["aspirina_previa"] = sn("RHEP24"), sn("RASP3")
    d["subtipo"] = b.STYPE
    for c, nome in DEFICITS.items():
        d[f"deficit_{nome}"] = sn(c)
    d["aspirina"] = b.RXASP.eq("Y").astype(int)
    d["heparina_baixa"] = b.RXHEP.eq("L").astype(int)
    d["heparina_media"] = b.RXHEP.isin(["M", "H"]).astype(int)  # "H" e o codigo de M no piloto
    d["reincidencia_14d"] = ((b.ISC14 == 1) | (b.NK14 == 1)).astype(int)  # isquemico ou tipo indeterminado
    d["avc_hemorragico_14d"] = b.H14
    d["sangramento_grave_14d"] = b.TRAN14                         # fora do cerebro
    d["morte_14d"] = b.ID14.where(b.SET14D.eq(1))
    d["morte_ou_dependencia_6m"] = b.OCCODE.map({1: 1, 2: 1, 3: 0, 4: 0})  # 0/9 = perdido -> nulo
    d["escore_original_6m"] = b.EXPDD
    return d


def verificar(d):
    assert len(d) == 19435 and d.mes_entrada.notna().all()
    assert d[PREDITORES + TRATAMENTOS].notna().all().all()
    assert d.idade.between(16, 99).all() and d.pressao_sistolica.between(70, 295).all()
    assert not (d.heparina_baixa & d.heparina_media).any()
    for c in ["reincidencia_14d", "avc_hemorragico_14d", "morte_ou_dependencia_6m"]:
        assert set(d[c].dropna().unique()) == {0, 1}


if __name__ == "__main__":
    d = limpar(pd.read_csv(BRUTO, encoding="cp1250", low_memory=False))
    verificar(d)
    d.to_csv(LIMPO, index=False)
    print(d.shape, "| nulos:", d.isna().sum()[lambda s: s > 0].to_dict())
    print(d[["reincidencia_14d", "avc_hemorragico_14d", "sangramento_grave_14d", "morte_14d", "morte_ou_dependencia_6m"]].agg(["sum", "mean"]).T)
