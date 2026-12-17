"""09 - Build the indicator-retrieval query set (benchmark/retrieval_queries.csv).

Each row is a natural-language phrase a user might type for an indicator, with the gold indicator.

scope
  core      gold is one of the 78 official ESG Framework indicators (the priority retrieval corpus)
  extended  gold is one of the other 117 portal indicators (reachable only by explicit queries)
  no_match  nothing in the 195 indicators answers it; a retriever should abstain (gold is empty)

category (how the phrase relates to the official indicator name)
  name        close to the official name           paraphrase  layperson rewording
  keyword     terse topic words                    jargon      abbreviation / technical wording
  ambiguous   several indicators are defensible; `acceptable_codes` lists the alternatives

SPLIT RULE (fixed before any retriever exists): stratified by (scope, category). Within each stratum
the rows are taken in query order and row j goes to "test" if j % 5 in (1, 3), else "dev" (about 40%
test), so dev and test have the same mix of name / keyword / paraphrase / jargon / ambiguous queries.
The TEST rows are frozen: do not tune aliases, prompts, weights or thresholds after reading test
results. If you do, test becomes dev and a new test set must be written.

CORRECTION LOG: a first rule (position within each indicator's list) put the name-style query of
almost every indicator in dev, so test was 74% paraphrases versus 41% overall. That would have made
test harder than dev and confounded any dev-vs-test comparison. It was caught by a balance check
before any retriever existed, so nothing was tuned against it.

Labels were written by the project author from the indicator names, NOT yet independently verified
(gold_verified=False). Ambiguity is labelled explicitly rather than hidden.

Run:  uv run python src/scripts/09-build-retrieval-queries.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------- core (78 Framework indicators)
CORE: dict[str, list[str]] = {
 "EN.CLC.CDDY.XD": ["n|cooling degree days", "p|how much air conditioning demand a country has", "p|days that need cooling"],
 "EN.CLC.CSTP.ZS": ["n|coastal protection", "p|how well are coastlines protected from flooding and erosion", "k|shoreline defences"],
 "EN.CLC.HDDY.XD": ["n|heating degree days", "p|how cold are the winters and how much heating is needed"],
 "EN.CLC.HEAT.XD": ["n|heat index 35", "p|number of days with dangerously high heat", "k|extreme heat days"],
 "EN.CLC.SPEI.XD": ["n|standardised precipitation evapotranspiration index", "k|drought index", "p|how dry or wet is the climate"],
 "EN.H2O.BDYS.ZS": ["n|bodies of water with good ambient water quality", "p|how clean are the rivers and lakes", "k|water quality"],
 "EN.LND.LTMP.DC": ["n|land surface temperature", "p|how hot is the ground", "k|land temperature"],
 "EN.POP.DNST": ["n|population density", "p|how crowded is the country in people per square kilometre", "k|people per sq km"],
 "ER.H2O.FWST.ZS": ["n|level of water stress", "p|is the country running out of water", "k|water stress"],
 "EN.ATM.PM25.MC.M3": ["j|PM2.5 air pollution", "p|how polluted is the air people breathe", "k|air quality exposure"],
 "EN.GHG.ALL.MT.CE.AR5": ["n|total greenhouse gas emissions", "p|how many greenhouse gases does a country emit in total", "j|GHG emissions in Mt CO2e"],
 "EN.GHG.ALL.PC.CE.AR5": ["n|greenhouse gas emissions per capita", "p|how many greenhouse gases does each person cause", "k|per person emissions"],
 "EN.GHG.CH4.MT.CE.AR5": ["n|methane emissions", "j|CH4 emissions", "p|how much methane does a country release"],
 "EN.GHG.CO2.LU.MT.CE.AR5": ["j|CO2 net fluxes from LULUCF", "p|carbon absorbed or released by land use and forests", "k|land use change carbon"],
 "EN.GHG.CO2.MT.CE.AR5": ["a|CO2 emissions", "n|carbon dioxide emissions total", "p|how much CO2 does the country emit", "j|CO2 Mt CO2e"],
 "EN.GHG.CO2.PC.CE.AR5": ["n|CO2 emissions per capita", "p|carbon dioxide emitted per person", "k|per capita carbon"],
 "EN.GHG.N2O.MT.CE.AR5": ["n|nitrous oxide emissions", "j|N2O emissions", "p|laughing gas released by the country"],
 "EG.EGY.PRIM.PP.KD": ["n|energy intensity of primary energy", "p|how much energy is needed per unit of GDP", "k|energy efficiency of the economy"],
 "EG.ELC.COAL.ZS": ["n|electricity production from coal", "p|how coal dependent is the power grid", "k|coal power share"],
 "EG.ELC.RNEW.ZS": ["n|renewable electricity output", "p|how much of the electricity comes from renewables", "a|green power grid"],
 "EG.FEC.RNEW.ZS": ["n|renewable energy consumption", "a|clean energy", "p|share of renewables in total energy use", "a|how green is the energy mix"],
 "EG.IMP.CONS.ZS": ["n|net energy imports", "p|how dependent is the country on imported energy", "k|energy import dependence"],
 "EG.USE.COMM.FO.ZS": ["n|fossil fuel energy consumption", "p|reliance on oil, gas and coal", "k|fossil fuel dependence"],
 "EG.USE.PCAP.KG.OE": ["n|energy use per capita", "p|how much energy does each person use", "j|kg of oil equivalent per person"],
 "AG.LND.AGRI.ZS": ["n|agricultural land", "p|how much of the country is farmland", "k|farmland share"],
 "AG.PRD.FOOD.XD": ["n|food production index", "p|is food output rising", "k|agricultural output"],
 "NV.AGR.TOTL.ZS": ["n|agriculture forestry and fishing value added", "p|how important is farming to the economy", "k|agriculture share of GDP"],
 "AG.LND.FRLS.HA": ["n|tree cover loss", "p|how much tree cover has disappeared", "a|hectares of forest lost"],
 "AG.LND.FRST.ZS": ["n|forest area", "p|how forested is the country", "k|forest cover"],
 "AG.LND.PFLS.HA": ["n|primary forest loss", "p|destruction of old-growth rainforest", "k|primary forest"],
 "EN.MAM.THRD.NO": ["n|threatened mammal species", "p|number of mammals at risk of extinction", "k|endangered animals"],
 "ER.H2O.FWTL.ZS": ["n|annual freshwater withdrawals", "p|how much freshwater is taken from internal resources", "k|water withdrawal"],
 "ER.PTD.TOTL.ZS": ["n|terrestrial and marine protected areas", "p|how much of the territory is protected nature", "k|protected areas"],
 "NY.ADJ.DFOR.GN.ZS": ["n|adjusted savings net forest depletion", "p|cost of forest depletion relative to national income", "k|forest depletion"],
 "NY.ADJ.DRES.GN.ZS": ["n|adjusted savings natural resources depletion", "p|cost of using up natural resources relative to income", "k|natural resource depletion"],
 "IT.NET.USER.ZS": ["n|individuals using the internet", "k|internet usage", "p|share of people who are online", "p|how many people have internet access"],
 "NY.GDP.MKTP.KD.ZG": ["j|GDP growth", "p|annual economic growth rate", "p|how fast is the economy growing"],
 "SE.ENR.PRSC.FM.ZS": ["n|gender parity index school enrollment", "p|are girls and boys equally enrolled in school", "p|ratio of girls to boys in primary and secondary school"],
 "SG.GEN.PARL.ZS": ["n|seats held by women in national parliaments", "k|women in parliament", "p|female representation in national politics"],
 "SL.TLF.CACT.FM.ZS": ["n|ratio of female to male labor force participation", "p|how many women work compared with men", "k|gender gap in labour participation"],
 "SP.UWT.TFRT": ["n|unmet need for contraception", "p|women who want family planning but cannot get it", "k|contraception gap"],
 "GOV_WGI_GE_EST": ["n|government effectiveness", "p|how well does the government work", "p|quality of public services and the civil service"],
 "GOV_WGI_RQ_EST": ["n|regulatory quality", "p|how good are the government's business regulations", "k|business regulation quality"],
 "GOV_WGI_VA_EST": ["n|voice and accountability", "p|do citizens have a say in choosing their government", "k|democratic participation and freedom of expression"],
 "SD.ESR.PERF.XQ": ["n|economic and social rights performance score", "p|how well are economic and social rights fulfilled", "k|social rights score"],
 "GB.XPD.RSDV.GD.ZS": ["n|research and development expenditure", "p|how much does the country invest in research", "j|R&D spending share of GDP"],
 "IP.JRN.ARTC.SC": ["n|scientific and technical journal articles", "p|number of research papers published", "k|scientific publications"],
 "IP.PAT.RESD": ["n|patent applications residents", "p|how many patents do locals file", "k|domestic patent filings"],
 "GOV_WGI_CC_EST": ["n|control of corruption", "p|how corrupt is the government", "k|public sector corruption"],
 "GOV_WGI_PV_EST": ["n|political stability", "p|is the country politically stable", "p|risk of political instability and violence"],
 "GOV_WGI_RL_EST": ["n|rule of law", "p|how much do people trust the courts and police", "k|contract and property rights enforcement"],
 "SM.POP.NETM": ["n|net migration", "p|more people arriving than leaving", "k|immigration minus emigration"],
 "EG.CFT.ACCS.ZS": ["n|access to clean fuels and technologies for cooking", "p|households cooking with clean fuels", "k|clean cooking"],
 "EG.ELC.ACCS.ZS": ["n|access to electricity", "p|how many people have power at home", "k|electrification"],
 "SH.H2O.SMDW.ZS": ["n|safely managed drinking water", "p|how many people have safe drinking water", "k|clean water supply"],
 "SH.STA.SMSS.ZS": ["n|safely managed sanitation services", "p|access to safe toilets and sewage", "k|sanitation access"],
 "SP.DYN.LE00.IN": ["n|life expectancy at birth", "k|life expectancy", "p|how long do people live", "p|average lifespan"],
 "SP.DYN.TFRT.IN": ["n|fertility rate", "p|how many children do women have on average", "k|births per woman"],
 "SP.POP.65UP.TO.ZS": ["n|population ages 65 and above", "p|share of elderly people", "k|ageing population", "p|how old is the population"],
 "SE.ADT.LITR.ZS": ["n|adult literacy rate", "p|how many adults can read and write", "k|literacy"],
 "SE.PRM.ENRR": ["n|primary school enrollment", "p|share of children enrolled in primary school", "k|primary enrolment"],
 "SE.XPD.TOTL.GB.ZS": ["n|government expenditure on education", "p|how much of public spending goes to schools", "k|education spending"],
 "SL.EMP.WORK.ZS": ["n|wage and salaried workers", "p|how many people work for a wage", "k|share of employees"],
 "SL.TLF.0714.ZS": ["k|child labour", "n|children in employment", "p|share of children aged 7 to 14 who work"],
 "SL.TLF.ACTI.ZS": ["n|labor force participation rate", "p|how many people are working or looking for work", "k|labour participation"],
 "SL.UEM.NEET.ME.ZS": ["n|youth not in education employment or training", "j|NEET rate", "p|young people neither studying nor working"],
 "SL.UEM.TOTL.ZS": ["k|unemployment rate", "p|how many people are out of work", "n|unemployment total share of labor force"],
 "SH.DTH.COMM.ZS": ["n|cause of death communicable diseases", "p|share of deaths from infectious diseases", "k|deaths from communicable disease"],
 "SH.DYN.MORT": ["n|under-5 mortality rate", "k|child mortality", "p|how many children die before age five", "p|children dying per 1000 births"],
 "SH.MED.BEDS.ZS": ["n|hospital beds", "p|how many hospital beds are there per 1000 people", "k|hospital capacity"],
 "SH.STA.OWAD.ZS": ["n|prevalence of overweight adults", "k|obesity rate", "p|share of adults who are overweight"],
 "SN.ITK.DEFC.ZS": ["n|prevalence of undernourishment", "k|hunger", "p|share of people who do not get enough food"],
 "SI.DST.FRST.20": ["n|income share held by lowest 20%", "p|how much of national income goes to the poorest fifth", "k|bottom quintile income"],
 "SI.POV.DDAY": ["n|poverty headcount ratio at $3.00 a day", "a|extreme poverty", "p|people living on less than three dollars a day"],
 "SI.POV.GINI": ["n|Gini index", "a|income inequality", "p|how unequal is the country"],
 "SI.POV.NAHC": ["n|poverty headcount at national poverty lines", "p|share of people below the official poverty line", "k|national poverty rate"],
 "SI.POV.UMIC": ["n|poverty headcount ratio at $8.30 a day", "p|people living on less than 8.30 dollars a day", "k|upper middle income poverty line"],
 "SI.SPR.PGAP": ["n|prosperity gap", "p|how far are people from the prosperity standard", "j|average shortfall from $28 a day"],
}

# ---------------------------------------------------------------- extended (other 117 indicators)
EXTENDED: list[tuple[str, str]] = [
 ("NY.GDP.PCAP.CD", "n|GDP per capita"), ("NY.GDP.PCAP.CD", "p|average income per citizen of the economy"),
 ("NY.GDP.MKTP.CD", "n|GDP in current US dollars"), ("NY.GDP.MKTP.CD", "p|how big is the economy"),
 ("SP.POP.TOTL", "n|total population"), ("SP.POP.TOTL", "p|how many people live in the country"),
 ("SP.POP.GROW", "n|population growth rate"),
 ("FP.CPI.TOTL.ZG", "k|inflation rate"), ("FP.CPI.TOTL.ZG", "p|how fast are prices rising"),
 ("EN.GHG.ALL.LU.MT.CE.AR5", "n|greenhouse gas emissions including land use change"),
 ("EN.GHG.CO2.RT.GDP.KD", "n|carbon intensity of GDP"), ("EN.GHG.CO2.RT.GDP.KD", "p|CO2 emitted per dollar of GDP"),
 ("EN.GHG.CO2.ZG.AR5", "p|how much have CO2 emissions changed since 1990"),
 ("EN.GHG.TOT.ZG.AR5", "p|percentage change in total greenhouse gas emissions from 1990"),
 ("EG.ELC.ACCS.RU.ZS", "n|access to electricity in rural areas"), ("EG.ELC.ACCS.RU.ZS", "k|rural electrification"),
 ("SE.PRM.CMPT.ZS", "n|primary completion rate"), ("SE.PRM.CMPT.ZS", "p|how many children finish primary school"),
 ("AG.SRF.TOTL.K2", "n|surface area"), ("AG.SRF.TOTL.K2", "p|land size in square kilometres"),
 ("HD_HCIP_OVRL_TO", "n|human capital index plus overall score"),
 ("NW.TOW.TO", "a|national comprehensive wealth"),
 ("NW.PCA.TO", "n|produced capital"), ("NW.PCA.TO", "p|value of factories machinery and infrastructure"),
 ("EN.GHG.CO2.TR.MT.CE.AR5", "n|CO2 emissions from transport"),
 ("EN.GHG.CH4.AG.MT.CE.AR5", "n|methane emissions from agriculture"),
 ("EN.GHG.CO2.PI.MT.CE.AR5", "p|CO2 from electricity and heat generation"),
 ("SL.UEM.NEET.FE.ME.ZS", "p|young women neither studying nor working"),
 ("SL.EMP.WORK.FE.ZS", "n|female wage and salaried workers"),
 ("NW.NCA.FTIM.TO", "k|timber natural capital"), ("NW.NCA.SAOI.TO", "p|value of oil reserves"),
 ("NW.NCA.MGOL.TO", "p|value of gold deposits"), ("NW.NFA.TO", "n|foreign assets"),
 ("EN.GHG.CO2.LU.DF.MT.CE.AR5", "p|carbon dioxide released by deforestation"),
]
ACCEPTABLE = {
 "a|CO2 emissions": ["EN.GHG.CO2.PC.CE.AR5"],
 "a|green power grid": ["EG.FEC.RNEW.ZS"],
 "a|clean energy": ["EG.ELC.RNEW.ZS"],
 "a|how green is the energy mix": ["EG.ELC.RNEW.ZS"],
 "a|hectares of forest lost": ["AG.LND.PFLS.HA"],
 "a|extreme poverty": ["SI.POV.UMIC"],
 "a|income inequality": ["SI.DST.FRST.20"],
 "a|national comprehensive wealth": ["NW.DOW.TO", "NW.TOW.PC"],
 "n|primary forest loss": ["AG.LND.FRLS.HA"],
 "n|tree cover loss": ["AG.LND.PFLS.HA"],
 "n|level of water stress": ["ER.H2O.FWTL.ZS"],
 "n|annual freshwater withdrawals": ["ER.H2O.FWST.ZS"],
 "p|carbon dioxide emitted per person": ["EN.GHG.ALL.PC.CE.AR5"],
 "k|per person emissions": ["EN.GHG.CO2.PC.CE.AR5"],
 "n|total greenhouse gas emissions": ["EN.GHG.ALL.LU.MT.CE.AR5"],
 "n|carbon intensity of GDP": ["EN.GHG.CO2.RT.GDP.PP.KD"],
 "p|CO2 emitted per dollar of GDP": ["EN.GHG.CO2.RT.GDP.PP.KD"],
}
# ---------------------------------------------------------------- no_match (not in the 195 indicators)
NO_MATCH = [
 "k|stock market return", "k|homicide rate", "p|number of tourists visiting the country", "k|exports of goods and services",
 "k|military spending", "k|happiness index", "k|house prices", "p|how much debt does the government owe",
 "k|smoking rates", "k|tax revenue", "p|electric vehicle sales", "p|number of Nobel prize winners",
 "p|average internet speed", "k|public transport quality", "p|life satisfaction survey results",
 "k|gender pay gap", "p|how generous are unemployment benefits", "k|cyber attacks", "k|ocean plastic pollution",
 "p|average rent for an apartment",
]
DIFFICULTY = {"n": "easy", "k": "medium", "j": "medium", "p": "medium", "a": "hard"}
CAT = {"n": "name", "k": "keyword", "j": "jargon", "p": "paraphrase", "a": "ambiguous"}


def split_of(j: int) -> str:
    return "test" if j % 5 in (1, 3) else "dev"


def main() -> None:
    cat = pd.read_parquet(ROOT / "data" / "processed" / "indicator_catalog.parquet").set_index("indicator_code")
    framework = set(cat.index[cat.in_framework])
    all_codes = set(cat.index)

    missing = framework - set(CORE)
    extra = set(CORE) - framework
    assert not missing, f"core indicators without queries: {sorted(missing)}"
    assert not extra, f"CORE contains non-framework codes: {sorted(extra)}"

    rows = []

    def add(code, raw, scope, i):
        t, q = raw.split("|", 1)
        acc = ACCEPTABLE.get(raw, [])
        assert all(a in all_codes for a in acc), (raw, acc)
        assert code is None or code in all_codes, code
        if scope == "extended":
            assert code not in framework, f"{code} is a Framework indicator, not extended"
        rows.append(dict(query=q, gold_indicator_code=code or "", acceptable_codes="|".join(acc), scope=scope,
                         category=CAT[t], difficulty="hard" if scope == "no_match" else DIFFICULTY[t],
                         split="", gold_verified=False,
                         notes="expected to abstain" if scope == "no_match" else ""))

    for code, qs in CORE.items():
        for i, raw in enumerate(qs):
            add(code, raw, "core", i)
    for i, (code, raw) in enumerate(EXTENDED):
        add(code, raw, "extended", i)
    for i, raw in enumerate(NO_MATCH):
        add(None, raw, "no_match", i)

    df = pd.DataFrame(rows)
    # stratified split: by (scope, category), in row order
    pos = df.groupby(["scope", "category"]).cumcount()
    df["split"] = [split_of(j) for j in pos]
    assert df["query"].str.lower().is_unique, df[df["query"].str.lower().duplicated(keep=False)]
    df.insert(0, "query_id", [f"R{i:03d}" for i in range(1, len(df) + 1)])
    out = ROOT / "benchmark"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "retrieval_queries.csv", index=False)

    print(f"{len(df)} queries -> benchmark/retrieval_queries.csv")
    print(pd.crosstab(df.scope, df.split).to_string())
    print(pd.crosstab(df.category, df.split).to_string())
    print(pd.crosstab(df.difficulty, df.split).to_string())
    print(f"core indicators covered: {df[df.scope == 'core'].gold_indicator_code.nunique()}/{len(framework)}")
    c = df[df.scope == "core"]
    print("core queries per indicator: min", c.groupby("gold_indicator_code").size().min(),
          "max", c.groupby("gold_indicator_code").size().max())


if __name__ == "__main__":
    main()
