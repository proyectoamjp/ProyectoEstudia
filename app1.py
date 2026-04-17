import os
import io
import base64
import tempfile
import datetime
import streamlit as st
from PIL import Image

# ─────────────────────────────────────────────
#  CONFIGURACIÓN DE PÁGINA
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Sistema EPP 👷",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
h1, h2, h3 { font-family: 'IBM Plex Mono', monospace; letter-spacing: -0.5px; }

#MainMenu, footer, header { visibility: hidden; }

section[data-testid="stSidebar"] { background: #10131c; border-right: 1px solid #1e2235; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

.stTabs [data-baseweb="tab-list"] { gap: 6px; background: transparent; }
.stTabs [data-baseweb="tab"] {
    background: #1a1d27; border: 1px solid #2e3148; border-radius: 8px;
    color: #7c8099; font-family: 'IBM Plex Mono', monospace;
    font-size: 13px; padding: 6px 16px;
}
.stTabs [aria-selected="true"] {
    background: #2e3148 !important; color: #e0e4f0 !important; border-color: #4a5080 !important;
}
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.2rem; }

.stButton > button[kind="primary"] {
    background: #3563e9 !important; border: none !important;
    border-radius: 8px !important; font-family: 'IBM Plex Mono', monospace !important;
    font-weight: 600 !important; letter-spacing: 0.3px !important;
}
.stButton > button[kind="primary"]:hover { background: #4a78ff !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  ESTADO DE SESIÓN
# ─────────────────────────────────────────────
if "historico" not in st.session_state:
    st.session_state.historico = []


# ─────────────────────────────────────────────
#  CARGA DE MODELOS (cacheados)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner="Cargando modelos YOLO…")
def cargar_modelos():
    from ultralytics import YOLO
    model_personas = YOLO("yolov8s.pt")
    model_epp      = YOLO("best.pt")
    return model_personas, model_epp


# ─────────────────────────────────────────────
#  FUNCIONES AUXILIARES
# ─────────────────────────────────────────────
def lista_en_espanol(items):
    if not items:   return ""
    if len(items) == 1: return items[0]
    return ", ".join(items[:-1]) + " y " + items[-1]


def hablar(texto, velocidad=130, volumen=1.0):
    try:
        import pyttsx3
        engine = pyttsx3.init()
        voces  = engine.getProperty("voices")
        seleccionada = None
        for preferida in ("Helena", "Sabina"):
            for v in voces:
                if preferida.lower() in v.name.lower():
                    seleccionada = v.id; break
            if seleccionada: break
        if not seleccionada:
            for v in voces:
                if "es" in v.id.lower() or "spanish" in v.name.lower():
                    seleccionada = v.id; break
        if seleccionada: engine.setProperty("voice", seleccionada)
        engine.setProperty("rate", velocidad)
        engine.setProperty("volume", volumen)
        engine.say(texto); engine.runAndWait(); engine.stop(); del engine
    except Exception:
        pass


def imagen_a_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75)
    return base64.b64encode(buf.getvalue()).decode()


def analizar_imagen(img: Image.Image, imagenes_referencia: list,
                    umbral_confianza: float, usar_voz: bool) -> dict:
    from deepface import DeepFace

    model_personas, model_epp = cargar_modelos()
    tmp  = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    img.save(tmp.name)
    ruta = tmp.name

    try:
        # ── Detección de personas ──
        results_personas = model_personas(ruta)
        person_boxes = [
            b for b in results_personas[0].boxes
            if model_personas.names[int(b.cls)] == "person"
        ]
        if len(person_boxes) == 0:
            return {"error": "no_persona"}
        if len(person_boxes) > 1:
            return {"error": "multiples_personas", "cantidad": len(person_boxes)}

        # ── Reconocimiento facial ──
        nombre_persona = "Desconocido"
        for ref in imagenes_referencia:
            if not os.path.exists(ref):
                continue
            nombre_etiqueta = os.path.splitext(os.path.basename(ref))[0]
            try:
                r = DeepFace.verify(img1_path=ruta, img2_path=ref,
                                    model_name="ArcFace", enforce_detection=False)
                if r["verified"]:
                    nombre_persona = nombre_etiqueta; break
            except Exception:
                pass

        # ── Detección de EPP ──
        results_epp = model_epp(ruta)
        checklist = {"Casco": ("❌", 0.0), "Chaleco": ("❌", 0.0), "Botas": ("❌", 0.0)}
        for box in results_epp[0].boxes:
            clase = model_epp.names[int(box.cls)]
            prob  = float(box.conf)
            if prob > umbral_confianza:
                if   clase == "helmet": checklist["Casco"]   = ("✅", prob)
                elif clase == "vest":   checklist["Chaleco"] = ("✅", prob)
                elif clase == "boots":  checklist["Botas"]   = ("✅", prob)

        # ── Voz ──
        if usar_voz:
            nombres_epp = {"Casco":"el casco","Chaleco":"el chaleco","Botas":"las botas"}
            faltantes = [nombres_epp[k] for k,v in checklist.items() if v[0]=="❌"]
            if faltantes:
                hablar("Llamando...", velocidad=100)
                hablar(f"Señor supervisor, el colaborador {nombre_persona} "
                       f"no cuenta con {lista_en_espanol(faltantes)}.", velocidad=120)

        return {
            "nombre":    nombre_persona,
            "checklist": checklist,
            "autorizado": all(v[0]=="✅" for v in checklist.values()),
        }
    finally:
        try: os.unlink(ruta)
        except Exception: pass


# ─────────────────────────────────────────────
#  RENDER: TARJETA DE RESULTADO
#  (todo inline — sin clases externas)
# ─────────────────────────────────────────────
def mostrar_resultado(resultado: dict):
    if "error" in resultado:
        if resultado["error"] == "no_persona":
            st.error("❌ No se detectó ninguna persona. Intenta con una foto más clara.")
        elif resultado["error"] == "multiples_personas":
            st.warning(f"👥 Se detectaron **{resultado['cantidad']} personas**. Solo se permite 1 colaborador por análisis.")
        return

    nombre     = resultado["nombre"]
    checklist  = resultado["checklist"]
    autorizado = resultado["autorizado"]

    G_BG="#0d2b1e"; G_TX="#3dca8a"; G_BD="#1d6b4a"
    R_BG="#2b0d0d"; R_TX="#e05757"; R_BD="#6b1d1d"
    C_BG="#13162b"; DIV="#1e2235"

    def badge(estado, prob):
        if estado == "✅":
            return (f"<span style='background:{G_BG};color:{G_TX};border:1px solid {G_BD};"
                    f"border-radius:6px;padding:4px 12px;font-size:13px;font-weight:600;"
                    f"font-family:IBM Plex Mono,monospace'>✅ {prob*100:.1f}%</span>")
        return     (f"<span style='background:{R_BG};color:{R_TX};border:1px solid {R_BD};"
                    f"border-radius:6px;padding:4px 12px;font-size:13px;font-weight:600;"
                    f"font-family:IBM Plex Mono,monospace'>❌ No detectado</span>")

    filas = ""
    for nom_epp, (estado, prob) in checklist.items():
        filas += (f"<div style='display:flex;justify-content:space-between;align-items:center;"
                  f"padding:11px 0;border-bottom:1px solid {DIV};font-size:15px;color:#c8ccdf'>"
                  f"<span style='font-weight:500'>{nom_epp}</span>{badge(estado,prob)}</div>")

    faltantes = [k for k,v in checklist.items() if v[0]=="❌"]
    if autorizado:
        banner = (f"<div style='background:{G_BG};border:1px solid {G_BD};border-radius:10px;"
                  f"padding:14px 20px;text-align:center;font-size:18px;font-weight:600;"
                  f"color:{G_TX};font-family:IBM Plex Mono,monospace;margin-top:1rem'>"
                  f"✅ Autorizado — puede ingresar</div>")
    else:
        banner = (f"<div style='background:{R_BG};border:1px solid {R_BD};border-radius:10px;"
                  f"padding:14px 20px;text-align:center;font-size:18px;font-weight:600;"
                  f"color:{R_TX};font-family:IBM Plex Mono,monospace;margin-top:1rem'>"
                  f"⛔ No autorizado — falta: {lista_en_espanol(faltantes)}</div>")

    st.markdown(
        f"<div style='background:{C_BG};border:1px solid {DIV};border-radius:14px;"
        f"padding:1.4rem 1.6rem;margin-top:0.5rem'>"
        f"<p style='font-size:11px;color:#555e80;font-family:IBM Plex Mono,monospace;"
        f"text-transform:uppercase;letter-spacing:1px;margin-bottom:4px'>Colaborador identificado</p>"
        f"<p style='font-size:26px;font-weight:700;color:#e0e4f0;margin:0 0 1rem;"
        f"font-family:IBM Plex Mono,monospace'>{nombre}</p>"
        f"{filas}{banner}</div>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        "<p style='font-family:IBM Plex Mono,monospace;font-size:18px;font-weight:600;"
        "color:#e0e4f0;margin-bottom:0'>EPP SYSTEM</p>"
        "<p style='font-size:11px;color:#555e80;margin-top:2px'>v2.0 — Panel de control</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown("<p style='font-size:11px;color:#555e80;text-transform:uppercase;"
                "letter-spacing:1px;margin-bottom:2px'>Umbral de confianza EPP</p>",
                unsafe_allow_html=True)
    umbral = st.slider("Umbral", 0.30, 0.95, 0.65, 0.05, "%.2f",
                       help="Prob. mínima para dar EPP por detectado.",
                       label_visibility="collapsed")
    st.caption(f"Valor actual: **{umbral:.2f}**")
    st.divider()

    st.markdown("<p style='font-size:11px;color:#555e80;text-transform:uppercase;"
                "letter-spacing:1px;margin-bottom:2px'>Imágenes de referencia facial</p>",
                unsafe_allow_html=True)
    refs_input   = st.text_area("Refs",
                                value="clara.jpg\nluisa.jpg\nPedro.jpg\nSara.jpg\nCamilo.jpg",
                                height=120, label_visibility="collapsed",
                                help="Una ruta por línea. Deben estar junto a app.py.")
    imagenes_ref = [r.strip() for r in refs_input.splitlines() if r.strip()]
    st.caption(f"{len(imagenes_ref)} referencias configuradas")
    st.divider()

    usar_voz = st.toggle("🔊 Alerta de voz", value=False,
                         help="Requiere pyttsx3. Avisa al supervisor si falta EPP.")
    st.divider()

    # Métricas rápidas
    hist       = st.session_state.historico
    total      = len(hist)
    auth_count = sum(1 for r in hist if r.get("autorizado"))
    rej_count  = total - auth_count
    st.markdown("<p style='font-size:11px;color:#555e80;text-transform:uppercase;"
                "letter-spacing:1px;margin-bottom:6px'>Sesión actual</p>",
                unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Total", total)
    c2.metric("✅",    auth_count)
    c3.metric("⛔",    rej_count)

    if hist:
        st.divider()
        if st.button("🗑️ Limpiar historial", use_container_width=True):
            st.session_state.historico = []
            st.rerun()


# ─────────────────────────────────────────────
#  ENCABEZADO
# ─────────────────────────────────────────────
st.markdown(
    "<h1 style='font-family:IBM Plex Mono,monospace;font-size:28px;font-weight:700;"
    "color:#e0e4f0;margin-bottom:2px'>👷 Sistema de Validación EPP</h1>"
    "<p style='color:#555e80;font-size:14px;margin-top:0'>"
    "Verificación de Elementos de Protección Personal para ingreso al área de trabajo</p>",
    unsafe_allow_html=True,
)
st.divider()

# ─────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────
tab_analisis, tab_historico = st.tabs(["📷  Análisis", "📋  Historial"])


# ══════════════ TAB 1 — ANÁLISIS ══════════════
with tab_analisis:
    fuente = st.radio(
        "Fuente", ["📁 Subir archivo", "📸 Cámara del PC"],
        horizontal=True, label_visibility="collapsed",
    )

    imagen_entrada = None

    if fuente == "📁 Subir archivo":
        col_up, col_prev = st.columns([1.1, 1], gap="large")
        with col_up:
            st.markdown("**Selecciona la imagen del colaborador**")
            archivo = st.file_uploader("img", type=["jpg","jpeg","png","webp"],
                                       label_visibility="collapsed")
            if archivo:
                imagen_entrada = Image.open(archivo).convert("RGB")
        with col_prev:
            if imagen_entrada:
                st.image(imagen_entrada, caption="Vista previa", use_container_width=True)
            else:
                st.markdown("<div style='border:1px dashed #2e3148;border-radius:10px;"
                            "height:200px;display:flex;align-items:center;"
                            "justify-content:center;color:#3a3f5c;font-size:13px'>"
                            "Sin imagen seleccionada</div>", unsafe_allow_html=True)

    else:
        col_cam, col_prev = st.columns([1.1, 1], gap="large")
        with col_cam:
            st.markdown("**Captura al colaborador con la cámara**")
            foto = st.camera_input("Capturar", label_visibility="collapsed",
                                   help="Pulsa el botón para tomar la foto.")
            if foto:
                imagen_entrada = Image.open(foto).convert("RGB")
        with col_prev:
            if imagen_entrada:
                st.image(imagen_entrada, caption="Foto capturada", use_container_width=True)
            else:
                st.markdown("<div style='border:1px dashed #2e3148;border-radius:10px;"
                            "height:200px;display:flex;align-items:center;"
                            "justify-content:center;color:#3a3f5c;font-size:13px'>"
                            "Esperando captura…</div>", unsafe_allow_html=True)

    st.divider()

    btn_analizar = st.button("🔍  Analizar imagen", type="primary",
                             disabled=(imagen_entrada is None),
                             use_container_width=True)

    if btn_analizar and imagen_entrada:
        with st.spinner("Analizando… persona → facial → EPP"):
            try:
                resultado = analizar_imagen(imagen_entrada, imagenes_ref, umbral, usar_voz)
            except Exception as e:
                st.error(f"Error durante el análisis: {e}")
                st.stop()

        # Guardar en histórico
        if "error" not in resultado:
            st.session_state.historico.append({
                "timestamp": datetime.datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
                "nombre":    resultado["nombre"],
                "casco":     resultado["checklist"]["Casco"][0],
                "chaleco":   resultado["checklist"]["Chaleco"][0],
                "botas":     resultado["checklist"]["Botas"][0],
                "autorizado": resultado["autorizado"],
                "thumbnail": imagen_a_base64(imagen_entrada.resize((80, 80))),
            })

        mostrar_resultado(resultado)

    elif imagen_entrada is None:
        st.markdown(
            "<p style='color:#3a3f5c;font-size:14px;text-align:center;padding:1.2rem 0'>"
            "⬆️  Sube o captura una imagen para comenzar</p>",
            unsafe_allow_html=True,
        )


# ══════════════ TAB 2 — HISTORIAL ══════════════
with tab_historico:
    hist = st.session_state.historico

    if not hist:
        st.markdown(
            "<div style='text-align:center;padding:3rem 0;color:#3a3f5c'>"
            "<p style='font-size:40px;margin-bottom:8px'>📋</p>"
            "<p style='font-size:15px'>Aún no hay registros en esta sesión.</p>"
            "<p style='font-size:13px'>Analiza un colaborador para verlo aquí.</p>"
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        total  = len(hist)
        auth   = sum(1 for r in hist if r["autorizado"])
        rech   = total - auth
        pct    = int(auth / total * 100) if total else 0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total registros", total)
        m2.metric("Autorizados ✅",  auth)
        m3.metric("Rechazados ⛔",   rech)
        m4.metric("Tasa aprobación", f"{pct}%")
        st.divider()

        C_BG="#13162b"; DIV="#1e2235"
        G_TX="#3dca8a"; G_BD="#1d6b4a"; G_BG="#0d2b1e"
        R_TX="#e05757"; R_BD="#6b1d1d"; R_BG="#2b0d0d"

        for entrada in reversed(hist):
            ok    = entrada["autorizado"]
            c_bord = G_BD if ok else R_BD
            c_text = G_TX if ok else R_TX
            label  = "AUTORIZADO" if ok else "RECHAZADO"

            def mb(e):
                c = G_TX if e=="✅" else R_TX
                return f"<span style='color:{c};font-weight:700'>{e}</span>"

            thumb = ""
            if entrada.get("thumbnail"):
                thumb = (f"<img src='data:image/jpeg;base64,{entrada['thumbnail']}' "
                         f"style='width:54px;height:54px;border-radius:8px;"
                         f"object-fit:cover;border:1px solid {DIV};flex-shrink:0'/>")

            st.markdown(
                f"<div style='background:{C_BG};border:1px solid {DIV};"
                f"border-left:3px solid {c_bord};border-radius:10px;"
                f"padding:12px 16px;margin-bottom:8px;"
                f"display:flex;align-items:center;gap:14px'>"
                f"{thumb}"
                f"<div style='flex:1;min-width:0'>"
                f"<div style='display:flex;align-items:center;gap:10px;margin-bottom:5px'>"
                f"<span style='font-size:16px;font-weight:700;color:#e0e4f0;"
                f"font-family:IBM Plex Mono,monospace'>{entrada['nombre']}</span>"
                f"<span style='font-size:11px;font-weight:700;color:{c_text};"
                f"border:1px solid {c_bord};border-radius:4px;padding:2px 8px'>{label}</span>"
                f"</div>"
                f"<div style='display:flex;gap:18px;font-size:13px;color:#7c8099'>"
                f"<span>🪖 {mb(entrada['casco'])}</span>"
                f"<span>🦺 {mb(entrada['chaleco'])}</span>"
                f"<span>👢 {mb(entrada['botas'])}</span>"
                f"</div>"
                f"</div>"
                f"<div style='font-size:11px;color:#3a3f5c;"
                f"font-family:IBM Plex Mono,monospace;white-space:nowrap'>"
                f"{entrada['timestamp']}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        st.divider()

        # Exportar CSV
        import csv, io as _io
        buf = _io.StringIO()
        writer = csv.DictWriter(
            buf, fieldnames=["timestamp","nombre","casco","chaleco","botas","autorizado"])
        writer.writeheader()
        for r in hist:
            writer.writerow({k: r[k] for k in
                             ["timestamp","nombre","casco","chaleco","botas","autorizado"]})

        st.download_button(
            "⬇️  Exportar historial CSV",
            data=buf.getvalue().encode("utf-8"),
            file_name=f"historial_epp_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            use_container_width=True,
        )
