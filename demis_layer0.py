"""
Demis Layer0 — 求職者エンジン
スライダー × AI人材生成（ガシャポン）× 1000人転送
"""
import numpy as np
import json
import io
import os
from dataclasses import dataclass, asdict
from typing import Literal

# streamlit/requests はUI（main・call_api）専用。E層(demis_e.run_chunk)が
# gen_population だけを import する際、これらが存在しない実行環境
# （Azure Functions / Durable Functions 等）でもL0モジュールを読めるよう
# import をガードする。L0のUIロジック・能力軸・生成式は一切変更しない。
try:
    import streamlit as st
    import requests
    _UI_OK = True
except ImportError:
    st = None
    requests = None
    _UI_OK = False

try:
    import pdfplumber
    PDF_OK = True
except:
    PDF_OK = False

# ─────────────────────────────────────────
# データ構造
# ─────────────────────────────────────────

@dataclass
class Person:
    gender: str
    age: int
    iq: int
    edu: str
    edu_score: float
    industry: str
    cc: float
    dcc: float
    fitness: float
    ki: float
    ika: float
    ai: float
    raku: float
    love: float

# ─────────────────────────────────────────
# 人口生成
# ─────────────────────────────────────────

def cl(v,a,b): return max(a,min(b,v))

def gen_population(n=1000, mode="jp", seed=None):
    rng = np.random.default_rng(seed)
    people = []
    EDU = [("高学歴",1.0),("大卒",0.65),("専門",0.38),("高卒",0.18),("中卒",0.05)]
    IND  = ["IT","製造","医療","金融","小売","公務","その他"]

    for _ in range(n):
        g = "男" if rng.random()<0.5 else "女"
        if mode == "jp":
            a   = int(rng.choice([18,25,32,42,52,61], p=[0.08,0.20,0.25,0.22,0.17,0.08]))
            a  += int(rng.integers(0,8))
            iq  = int(cl(round(100+rng.normal(0,15)),60,160))
            b   = rng.random()
            boost = cl((iq-100)/15,-1,2)
            pH = cl(0.08+boost*0.04,0.01,0.30)
            pU = cl(0.30+boost*0.05,0.05,0.50)
            if b<pH:             edu,es="高学歴",1.0
            elif b<pH+pU:        edu,es="大卒",0.65
            elif b<pH+pU+0.25:   edu,es="専門",0.38
            elif b<pH+pU+0.57:   edu,es="高卒",0.18
            else:                edu,es="中卒",0.05
            ind = IND[int(rng.choice(len(IND),p=[0.20,0.18,0.15,0.12,0.12,0.08,0.15]))]
            cc  = cl(0.45+(iq-100)/150+rng.normal(0,0.15),0,1)
            dcc = cl(0.04+rng.normal(0,0.04),0,0.25)
            bm = {(18,29):0.80,(30,39):0.70,(40,49):0.60,(50,59):0.45,(60,99):0.30}
            bf = {(18,29):0.60,(30,39):0.50,(40,49):0.40,(50,59):0.30,(60,99):0.20}
            t  = bm if g=="男" else bf
            base = next(v for (lo,hi),v in t.items() if lo<=a<=hi)
            if rng.random()<0.07: base=cl(base*0.35,0.05,0.25)
            fit = cl(base+rng.normal(0,0.08),0.05,1.0)
        else:
            a   = int(rng.integers(18,65))
            iq  = int(rng.integers(60,161))
            edu,es = EDU[int(rng.integers(0,5))]
            ind = IND[int(rng.integers(0,7))]
            cc  = float(rng.random())
            dcc = float(rng.random()*0.25)
            fit = float(rng.random())

        ki   = cl(dcc*3+rng.normal(0,0.12)+0.30,0,1)
        ika  = cl((1-cc)*0.5+rng.normal(0,0.10)+0.15,0,1)
        ai_v = cl((a-25)/60+rng.normal(0,0.10)+0.15,0,1)
        raku = cl((iq-70)/90*0.6+rng.normal(0,0.12)+0.20,0,1)
        love = cl(fit*0.3+cc*0.3+rng.normal(0,0.12)+0.20,0,1)

        people.append(Person(g,a,iq,edu,es,ind,cc,dcc,fit,ki,ika,ai_v,raku,love))
    return people

# ─────────────────────────────────────────
# テキスト抽出
# ─────────────────────────────────────────

def extract_text(f):
    name = f.name.lower()
    try: raw=f.getvalue()
    except: f.seek(0); raw=f.read()
    if not raw: return ""
    if name.endswith(".txt"):
        for enc in ["utf-8","shift_jis","cp932"]:
            try: return raw.decode(enc)
            except: pass
        return raw.decode("utf-8",errors="ignore")
    if name.endswith(".pdf") and PDF_OK:
        try:
            texts=[]
            with pdfplumber.open(io.BytesIO(raw)) as pdf:
                for p in pdf.pages:
                    t=p.extract_text()
                    if t and t.strip(): texts.append(t)
            r="\n".join(texts)
            if r.strip(): return r
        except: pass
    return ""

# ─────────────────────────────────────────
# API呼び出し
# ─────────────────────────────────────────

def call_api(api_key, prompt, provider, az_ep, az_dp):
    try:
        if provider=="Azure OpenAI" and az_ep and api_key:
            url = az_ep.rstrip("/")+"/openai/deployments/"+az_dp+"/chat/completions?api-version=2025-01-01-preview"
            res = requests.post(url,
                headers={"api-key":api_key,"Content-Type":"application/json"},
                json={"max_completion_tokens":4000,"messages":[{"role":"user","content":prompt}]},
                timeout=30)
        else:
            res = requests.post("https://api.deepseek.com/v1/chat/completions",
                headers={"Authorization":"Bearer "+api_key,"Content-Type":"application/json"},
                json={"model":"deepseek-chat","max_tokens":4000,"messages":[{"role":"user","content":prompt}]},
                timeout=30)
        data = res.json()
        if data.get("choices"): return data["choices"][0]["message"]["content"]
        return "APIエラー："+str(data)
    except Exception as ex:
        return "エラー："+str(ex)

# ─────────────────────────────────────────
# スライダーラベル
# ─────────────────────────────────────────

IQ_L  = ["極低(60台)","低め(70台)","やや低(80台)","平均以下(85-90)","平均(95-105)",
         "平均以上(105-110)","やや高(110-115)","高い(115-120)","非常に高い(120-130)","天才級(130+)"]
EDU_L = ["不問(中卒可)","高卒以上","高卒~専門","専門卒程度","専門~大卒",
         "大卒程度","大卒以上","有名大卒","難関大卒","旧帝・早慶以上"]
CC_L  = ["文化資本ゼロ","非常に低い","低い","やや低い","中程度",
         "やや高い","高い","非常に高い","極めて高い","最高水準"]
DCC_L = ["向上心なし","ほぼなし","低い","やや低い","標準的",
         "やや高い","高い","非常に高い","極めて高い","狂気的な向上心"]
FIT_L = ["体力ほぼゼロ","非常に低い","低い","やや低い","標準",
         "やや高い","高い","非常に高い","アスリート級","超人的体力"]

# ─────────────────────────────────────────
# Streamlit UI
# ─────────────────────────────────────────

def main():
    st.set_page_config(page_title="Demis Layer0", layout="wide", page_icon="👤")
    st.title("👤 Demis Layer0 — 求職者エンジン")
    st.caption("スライダーで条件設定 → AI人材生成 → 1000人をLayer1に転送")

    # ─── リセットボタン
    if st.button("🔄 新規作成（リセット）", key="reset_all"):
        for k in ["generated_person","cv_text","cv_eval_result","cv_match_pct",
                   "transfer_data","transfer_pop","show_dist"]:
            st.session_state[k] = None
        st.session_state.show_dist = False
        st.session_state["upload_counter"] = st.session_state.get("upload_counter", 0) + 1
        st.rerun()

    # セッション初期化
    if "generated_person" not in st.session_state:
        st.session_state.generated_person = None
    if "cv_text" not in st.session_state:
        st.session_state.cv_text = None
    if "show_dist" not in st.session_state:
        st.session_state.show_dist = False
    if "cv_eval_result" not in st.session_state:
        st.session_state.cv_eval_result = None
    if "cv_match_pct" not in st.session_state:
        st.session_state.cv_match_pct = None
    if "upload_counter" not in st.session_state:
        st.session_state.upload_counter = 0

    # ─── サイドバー
    with st.sidebar:
        st.header("API設定")
        provider = st.radio("プロバイダー", ["DeepSeek","Azure OpenAI"],
                           horizontal=True, index=1)
        az_key=""; az_endpoint=""; az_deploy="gpt-5.1"
        if provider=="DeepSeek":
            api_key = st.text_input("DeepSeek APIキー", type="password",
                                    value=os.environ.get("DEEPSEEK_API_KEY",""))
        else:
            az_key     = st.text_input("Azure OpenAI APIキー", type="password",
                                       value=os.environ.get("AZURE_OPENAI_KEY",""))
            az_endpoint= st.text_input("エンドポイント",
                                       value=os.environ.get("AZURE_OPENAI_ENDPOINT",""))
            az_deploy  = st.text_input("デプロイ名", value="gpt-5.1")
            api_key    = az_key
        st.session_state["provider"]    = provider
        st.session_state["az_endpoint"] = az_endpoint
        st.session_state["az_deploy"]   = az_deploy

    # ─── スライダー
    st.subheader("求める人材の条件")
    c1,c2,c3 = st.columns(3)
    with c1:
        s_iq  = st.slider("IQ水準",    1,10,5, key="s_iq")
        s_edu = st.slider("学歴",      1,10,5, key="s_edu")
    with c2:
        s_cc  = st.slider("文化資本",  1,10,5, key="s_cc")
        s_dcc = st.slider("熱意・野心",1,10,5, key="s_dcc")
    with c3:
        s_fit = st.slider("体力",      1,10,5, key="s_fit")

    # ─── 作成ボタン（右下）
    _, btn_col = st.columns([3,1])
    with btn_col:
        create_btn = st.button("✨ この条件で人材を作成", use_container_width=True)

    if create_btn:
        if not api_key:
            st.warning("サイドバーにAPIキーを入力してください")
        else:
            prompt = "\n".join([
                "あなたはDemis採用AIです。",
                "以下の条件に合致する架空の人物プロファイルを日本語で生成してください。",
                "",
                "条件：",
                "- IQ水準："+IQ_L[s_iq-1],
                "- 学歴："+EDU_L[s_edu-1],
                "- 文化資本："+CC_L[s_cc-1],
                "- 熱意・野心："+DCC_L[s_dcc-1],
                "- 体力："+FIT_L[s_fit-1],
                "",
                "出力形式：",
                "【基本情報】年齢・性別・最終学歴・職歴",
                "【能力プロファイル】具体的なエピソードで描写",
                "【感情プロファイル】喜怒哀楽愛をそれぞれ具体的に描写した上で、各感情を0-10で数値化せよ",
                "  喜(ki)=X, 怒(ika)=X, 哀(ai)=X, 楽(raku)=X, 愛(love)=X",
                "【この人物の本音】建前と本音の違いを1文で",
                "【採用担当者へのメモ】どう扱えば活きるか2文で",
            ])
            with st.spinner("AIが人材を生成中..."):
                result = call_api(api_key, prompt, provider, az_endpoint, az_deploy)
            st.session_state.generated_person = result

    # ─── 生成された人材の表示
    if st.session_state.generated_person:
        st.divider()
        st.subheader("生成された人材プロファイル")
        st.code(st.session_state.generated_person, language=None)
        fname = "demis_"+str(s_iq)+str(s_edu)+str(s_cc)+str(s_dcc)+str(s_fit)+".txt"
        st.download_button("📄 この人材をダウンロード",
            st.session_state.generated_person.encode("utf-8"), fname, "text/plain")

    # ─── 人生経歴書アップロード（複数対応・1.44MB上限）
    st.divider()
    st.subheader("📎 人生経歴書アップロード")
    st.caption("履歴書・職務経歴書・資格証明・ポートフォリオ等、なんでも複数アップロード可（1ファイル1.44MB上限）")
    cv_files = st.file_uploader("人生経歴書 PDF/TXT（複数可）", type=["pdf","txt"],
                                 accept_multiple_files=True, key=f"cv_multi_{st.session_state.upload_counter}")
    if cv_files:
        all_texts = []
        oversized = []
        for f in cv_files:
            if f.size > 1440000:  # 1.44MB
                oversized.append(f.name)
                continue
            text = extract_text(f)
            if text.strip():
                all_texts.append(f"--- {f.name} ---\n{text}")
        if oversized:
            st.warning(f"⚠ 以下のファイルは1.44MBを超えています: {', '.join(oversized)}")
        if all_texts:
            combined = "\n\n".join(all_texts)
            st.session_state.cv_text = combined
            st.success(f"{len(all_texts)}件の経歴書を読み込み完了")

    # ─── 応募したい求人（コピペ欄）
    st.subheader("📋 応募したい求人（任意）")
    st.caption("求人票の内容をコピペしてください。マッチング分析に使用します")
    job_paste = st.text_area("求人情報を貼り付け", height=120, key="job_paste",
                              placeholder="例：【職種】ITエンジニア【年収】400万〜600万【必須スキル】Python, AWS...")

    if st.session_state.cv_text:
        if api_key:
            if st.button("この経歴書をDemis評価する", key="cv_eval_btn"):
                raw_text = st.session_state.cv_text
                total_len = len(raw_text)
                limit = 15000  # API送信上限

                if total_len <= limit:
                    cv_preview = raw_text
                else:
                    cv_preview = raw_text[:limit]
                    st.warning(
                        f"⚠ この作品は全{total_len:,}文字のうち先頭{limit:,}文字を分析しました。"
                        f"全文評価が必要な場合は分割評価をお勧めします。"
                    )

                job_context = ""
                if job_paste:
                    job_context = "\n".join([
                        "",
                        "【応募先求人情報】",
                        job_paste[:1000],
                        "",
                        "【求人マッチング度】",
                        "この求人と経歴書の適合度を以下の形式で必ず出力せよ：",
                        "マッチング度: XX% (0-100)",
                        "マッチしている点: 箇条書き",
                        "不足している点: 箇条書き",
                        "改善すれば届く点: 具体的なアクション1つ",
                    ])

                overflow_note = ""
                if total_len > limit:
                    overflow_note = f"\n\n※提出された経歴書は全{total_len}文字ですが、先頭{limit}文字のみ提供されています。提供された範囲内で最善の評価を行ってください。情報量が多い場合は「整理すべきポイント」としてツッコミを入れてください。冗長な箇所、矛盾、強調すべき点を指摘してください。"

                prompt_cv = "\n".join([
                    "以下はこの人物の人生経歴書です。履歴書・職務経歴書だけでなく、",
                    "ポエム・日記・作品・自己表現などあらゆる提出物が含まれます。",
                    "すべての提出物から人物像を立体的に読み取り、Demis評価を行ってください。",
                    "",
                    cv_preview,
                    "",
                    "【基本情報】年齢・性別・学歴・職歴の推定",
                    "【能力プロファイル】IQ・学歴・文化資本・熱意・体力を1-10で数値化し根拠を述べよ",
                    "【感情プロファイル（喜怒哀楽愛）】",
                    "  提出物の文体・語彙・テーマから感情の傾向を分析せよ。",
                    "  ポエムや作品がある場合はそこから哀・愛・喜の深さを重点的に抽出せよ。",
                    "  喜(ki)=X, 怒(ika)=X, 哀(ai)=X, 楽(raku)=X, 愛(love)=X",
                    "  各スコアの根拠を1文で述べよ。",
                    "【推定本音】建前と本音の乖離を1文で",
                    "【総合レポート】この人物の強み・弱み・活かし方を3文で",
                    overflow_note,
                    job_context,
                ])
                with st.spinner("評価中..."):
                    result = call_api(api_key, prompt_cv, provider, az_endpoint, az_deploy)
                st.session_state.cv_eval_result = result
                # マッチング度を抽出して保存
                if job_paste:
                    import re
                    match_pct = re.search(r"マッチング度[:：]\s*(\d+)", result)
                    st.session_state.cv_match_pct = int(match_pct.group(1)) if match_pct else None
                else:
                    st.session_state.cv_match_pct = None

    # ─── 評価結果の永続表示（ボタン押し直しても消えない）
    if st.session_state.cv_eval_result:
        st.divider()
        st.subheader("📋 Demis評価結果")
        st.code(st.session_state.cv_eval_result, language=None)
        if st.session_state.cv_match_pct is not None:
            pct = st.session_state.cv_match_pct
            filled = pct // 10
            bar = "█" * filled + "░" * (10 - filled)
            if pct >= 70:
                st.success(f"🎯 求人マッチング度: {bar} **{pct}%** — 高適合")
            elif pct >= 40:
                st.warning(f"📊 求人マッチング度: {bar} **{pct}%** — 改善余地あり")
            else:
                st.error(f"⚠ 求人マッチング度: {bar} **{pct}%** — 要スキルアップ")
        st.download_button("📄 評価レポートをダウンロード",
            st.session_state.cv_eval_result.encode("utf-8"),
            "demis_cv_eval.txt", "text/plain", key="cv_dl_btn")

    if not st.session_state.cv_text and cv_files:
        st.error("テキストを抽出できませんでした")

    # ─── 1000人をLayer1に転送
    st.divider()
    st.subheader("🚀 1000人をLayer1に転送")
    st.caption("日本統計・ランダム・棒グラフ分布の3種類で1000人を生成")

    tc1, tc2, tc3 = st.columns(3)
    with tc1:
        if st.button("🇯🇵 日本統計1000人", use_container_width=True):
            with st.spinner("1000人を生成中..."):
                pop = gen_population(1000, "jp")
                data = [asdict(p) for p in pop]
                json_str = json.dumps(data, ensure_ascii=False)
            st.session_state["transfer_data"] = json_str
            st.session_state["transfer_pop"] = data
            st.success("1000人の生成が完了しました")

    with tc2:
        if st.button("🎲 ランダム1000人", use_container_width=True):
            with st.spinner("1000人を生成中..."):
                pop = gen_population(1000, "rnd")
                data = [asdict(p) for p in pop]
                json_str = json.dumps(data, ensure_ascii=False)
            st.session_state["transfer_data"] = json_str
            st.session_state["transfer_pop"] = data
            st.success("1000人の生成が完了しました")

    with tc3:
        if st.button("📊 棒グラフ分布で作成", use_container_width=True):
            with st.spinner("1000人を生成中..."):
                pop = gen_population(1000, "jp")
                data = [asdict(p) for p in pop]
                json_str = json.dumps(data, ensure_ascii=False)
            st.session_state["transfer_data"] = json_str
            st.session_state["transfer_pop"] = data
            st.success("1000人の生成が完了しました（分布表示中）")

    # ─── 棒グラフ分布表示（全モード共通で表示）
    if st.session_state.get("transfer_pop"):
        pop_data = st.session_state["transfer_pop"]
        st.divider()
        st.subheader("📊 1000人の能力・感情分布")

        # 能力5軸の分布
        st.caption("■ 能力5軸")
        ax_names = ["IQ", "熱意(dcc)", "学歴(edu)", "体力(fit)", "文化資本(cc)"]
        ax_keys  = ["iq",  "dcc",      "edu_score", "fitness",  "cc"]
        ax_cols  = st.columns(5)
        for i, (name, key) in enumerate(zip(ax_names, ax_keys)):
            vals = [p.get(key, 0) for p in pop_data]
            if key == "iq":
                vals = [(v - 60) / 100 for v in vals]  # 0-1正規化
            elif key == "dcc":
                vals = [min(1, v * 4) for v in vals]   # 0-0.25 → 0-1
            avg = np.mean(vals)
            with ax_cols[i]:
                filled = int(round(avg * 10))
                bar = "█" * filled + "░" * (10 - filled)
                st.markdown(f"**{name}**")
                st.code(f"{bar} {avg*10:.1f}", language=None)

        # 感情5軸の分布（喜怒哀楽愛）
        st.caption("■ 感情5軸（喜怒哀楽愛）")
        em_names = ["喜(ki)", "怒(ika)", "哀(ai)", "楽(raku)", "愛(love)"]
        em_keys  = ["ki",     "ika",     "ai",     "raku",     "love"]
        em_cols  = st.columns(5)
        for i, (name, key) in enumerate(zip(em_names, em_keys)):
            vals = [p.get(key, 0) for p in pop_data]
            avg = np.mean(vals)
            with em_cols[i]:
                filled = int(round(avg * 10))
                bar = "█" * filled + "░" * (10 - filled)
                st.markdown(f"**{name}**")
                st.code(f"{bar} {avg*10:.1f}", language=None)

    if st.session_state.get("transfer_data"):
        st.download_button(
            "📥 1000人データをダウンロード（Layer1にアップロード）",
            st.session_state["transfer_data"].encode("utf-8"),
            "demis_1000people.json",
            "application/json",
            use_container_width=True
        )
        st.info("このファイルをLayer1にアップロードしてください")

if __name__=="__main__":
    main()
