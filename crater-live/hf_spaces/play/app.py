"""Play Crater against the released model. Gradio + ZeroGPU. CRATER_FAKE_MODEL=1: local stub opponent, no GPU, no download."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
try:
    import spaces                      # MUST come before anything that touches CUDA; no-op decorator off ZeroGPU
    gpu = spaces.GPU(duration=75)
except ImportError:
    def gpu(f): return f
import gradio as gr
import flow, maps, model as M, preview, render
from crater15 import par_sim as P, prompt as Pr

if M.FAKE: OPPONENT = M.FakeModel()
else:
    _tok, _m = M.load_hf(); OPPONENT = M.HFModel(_tok, _m)     # module level: ZeroGPU intercepts .to("cuda")

INTRO = """# Agent Armageddon: play against the model
*(Agent Armageddon, internal name: crater.)* Both players choose **at the same time** and neither sees the other's move. Each round you may walk, jump and shoot (one shot, in the order you like);
the model gets the same state text you see in *Rules and prompt* and answers with a `\\boxed{...}` move. Reduce the model's HP to zero, or have more HP after 25 rounds.
**Strict rules: an invalid answer ends the match and counts as a loss** (the evaluation harness rule; for you the sliders make it impossible). **Friendly mode** (default on) instead
lets the model skip the round (walk 0, no shot) when its reply is cut off or unparsable. The evaluation harness allows 4096 reply tokens; this demo allows 1500 (about 97% of its replies fit).
The model is a small research checkpoint (3B, scored 0.17 against a naive bot); expect it to miss a lot, and to lose sometimes by an invalid reply."""
FOOT = ("Trained with Halo for the WhiteCircle Halo competition. Model: [CKL/Ministral-3B-Armageddon-0.1](https://huggingface.co/CKL/Ministral-3B-Armageddon-0.1) (folder `ckpt/step-0120`, base Ministral-3-3B-Base-2512). "
        "Writeup: WRITEUP_LINK_PLACEHOLDER. Each round takes one GPU call (about 15 to 30 s); visitors have a small daily ZeroGPU quota.")
WEAPONS = ["bazooka", "grenade"]


def _status(sess, game):
    s = game.s; r = P.round_of(s)
    if game.end: return f"<div class='sbar'><b>Match over</b> after {len(game.rounds)} rounds</div>"
    hs = sess["human"]; w = P.wind_of(s.seed, r)
    cell = lambda k, v, c="": f"<span class='sc {c}'><i>{k}</i> {v}</span>"
    return ("<div class='sbar'>" + cell("Opponent", "Bot" if sess.get("opp") == "bot" else "AI model", "foe") + cell("Round", f"{r + 1}/{sess['cap']}") + cell("You HP", s.worms[hs].hp, "me") + cell("Bot HP" if sess.get("opp") == "bot" else "Model HP", s.worms[1 - hs].hp, "foe")
            + cell("Wind", f"{w:+d}") + cell("Grenades", s.ammo[hs].get("grenade", 0)) + cell("Map", f"{sess['kind']} {maps.KIND_IDS[sess['kind']]}") + cell("Seat", f"{'AB'[hs]}1") + "</div>")


def _mode(friendly): return "**Mode: FRIENDLY** (a cut-off or unparsable model reply = the model skips the round)" if friendly else "**Mode: STRICT RULES** (an invalid or cut-off model reply ends the match and you win)"


OPPS = {"VS BOT": "bot", "VS LLM": "ai"}   # VS LLM = Ministral-3B-Armageddon-0.1 on ZeroGPU
OPP_LABELS = list(OPPS)
FIRE_BOT, FIRE_AI = "Fire!", "Fire! (model answers at the same time)"


def _opp(sess): return sess.get("opp", "ai") if sess else "ai"


def _view(sess, msg="", friendly=True):
    game = flow.replay(sess); last = game.rounds[-1] if game.rounds else None
    img = render.draw(game, sess["human"], last, f"{sess['kind']} {maps.KIND_IDS[sess['kind']]} | blue = you, orange = {'bot' if _opp(sess) == 'bot' else 'model'} | " + LEGEND)
    mt = sess["model_texts"]; meta = sess["model_meta"]
    bot = _opp(sess) == "bot"
    reply = mt[-1] if (mt and bot) else (mt[-1] + (f"\n\n[{meta[-1]['tokens']} tokens, {meta[-1]['seconds']} s, finish={meta[-1]['finish']}, parsed move: {meta[-1]['box']}"
                       + (f", INVALID: {meta[-1]['invalid']}" if meta[-1]["invalid"] else "") + "]")) if mt else "(no model reply yet)"
    if bot: info = "**Opponent: Bot** (scripted eval bot bot:naive:12, answers instantly, no GPU). " + (f"Last {mt[-1]}." if mt else "")
    elif meta:
        m = meta[-1]; info = f"{_mode(friendly)}. Last model reply: {m['tokens']} tokens in {m['seconds']} s, finish={m['finish']}" + (f"; **skipped this round: {m['skipped']}**" if m.get("skipped") else "") + (f"; INVALID: {m['invalid']}" if m["invalid"] else "") + "."
    else: info = "**Opponent: AI model.** " + _mode(friendly)
    return sess, img, _status(sess, game), flow.outcome_text(sess, game) or msg, reply, flow.log_text(sess, game), info


LEGEND = "dashed = last round | green = preview (arrow: 0 = right, 90 = up; ring = walk target)"


def aim(sess, walk, jump, weapon, angle, power, fuse, shoot_first):
    """Live preview: redraw the map with the planned shot (real engine physics, no model call) + one-line readout."""
    if not sess: return gr.update(), ""
    game = flow.replay(sess)
    if game.end: return gr.update(), ""
    pv = preview.plan(game, sess["human"], walk or 0, jump, weapon, angle, power, fuse, shoot_first)
    last = game.rounds[-1] if game.rounds else None
    return render.draw(game, sess["human"], last, f"{sess['kind']} {maps.KIND_IDS[sess['kind']]} | blue = you, orange = model | {LEGEND}", pv), preview.readout(pv)


def new_match(kind_choice, seat_choice, friendly=True, opp_choice=OPP_LABELS[0]):
    kid = kind_choice.split()[0] if kind_choice and kind_choice != "random" else None
    sess = flow.new_session(kid, 0 if seat_choice.startswith("A") else 1, opp=OPPS.get(opp_choice, "bot"))
    return _view(sess, friendly=friendly)


@gpu
def _round_ai(sess, text, friendly): return flow.play_round(sess, OPPONENT, text, friendly)


def fire(sess, walk, jump, weapon, angle, power, fuse, shoot_first, friendly, opp_choice=OPP_LABELS[0]):
    """Bot rounds never touch the GPU function (no ZeroGPU quota); only the AI path calls the @gpu one."""
    if not sess: return _view(flow.new_session(opp=OPPS.get(opp_choice, "bot")), friendly=friendly)
    if sess.get("end"): return _view(sess, "The match is over: start a new one.", friendly)
    sess["opp"] = OPPS.get(opp_choice, sess.get("opp", "ai"))
    text = flow.human_move_text(walk, jump, weapon, angle, power, fuse, shoot_first)
    sess2, game, err = flow.play_round(sess, None, text) if sess["opp"] == "bot" else _round_ai(sess, text, friendly)
    return _view(sess2, ("Not played: " + err) if err else "", friendly)


def prompt_preview(sess):
    if not sess: return ""
    g = flow.replay(sess)
    return "" if g.end else flow.prompt_for(g, 1 - sess["human"]).rsplit("\n\nReply:\n", 1)[0]


import base64
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "header_260.jpg"), "rb") as _f:
    HDR_HTML = "<img class='hdrimg' alt='Agents Armageddon' src='data:image/jpeg;base64," + base64.b64encode(_f.read()).decode() + "'>"

CSS = """
.hdrcol{flex:0 0 260px!important;max-width:260px}.hdrimg{display:block;width:260px;max-width:100%;height:auto;border-radius:12px;border:1px solid #2c3648}
@media (max-width:1000px){.hdrcol{display:none!important}}
.gradio-container,.gradio-container.fillable,.app{max-width:100%!important;width:100%!important;padding:6px 8px!important;margin:0!important}
.gradio-container .row{width:100%}.gr-accordion,.gradio-container .accordion{width:100%}
footer,.gradio-container footer,.built-with,.show-api,.settings{display:none!important}
.strip{display:flex;gap:10px;align-items:baseline;padding:2px 2px 4px;font-size:13px;color:#9aa4b2;white-space:nowrap;overflow:hidden}
.strip b{color:#ff9a3c;font-size:18px}
.sbar{display:flex;flex-wrap:wrap;gap:4px 8px;font-size:13px;padding:4px 8px;background:#1b2230;border-radius:6px;border:1px solid #2c3648}
.sbar .sc i{color:#8b96a8;font-style:normal;margin-right:3px}.sbar .sc{color:#e6e9ef;font-weight:600}
.sbar .me{color:#5aa2ff}.sbar .foe{color:#ff9a3c}
.gradio-container .block:has(.hdrimg){padding:0!important;border:0!important;background:none!important}
.gradio-container .block{padding:4px 6px!important}
.ctl,.ctl .form,.gradio-container .column,.gradio-container .gap{gap:4px!important}.ctl .form{flex-wrap:nowrap!important}.ctl .form>*{min-width:0!important;flex:1 1 0}.gradio-container .column.gap{gap:4px!important}
.ctl{gap:4px!important}.ctl .row{flex-wrap:nowrap!important;gap:6px!important}.ctl .row>*{min-width:0!important}
.ctl label span,.ctl .block-info{font-size:12px!important;margin-bottom:2px!important}
.ctl input[type=number]{width:46px!important;padding:2px 4px!important;height:22px!important}
.ctl input[type=range]{height:4px!important}
.ctl .wrap{gap:4px!important}.ctl label.svelte-1mhtq7j,.ctl .wrap label{padding:3px 8px!important;font-size:12px!important}
.ctl button{min-height:30px!important;padding:4px 10px!important}
.ctl input[type=text],.ctl input.border-none{height:28px!important;font-size:12px!important}
.firebtn{min-height:40px!important;font-size:15px!important}
.toprow{align-items:center!important;flex-wrap:nowrap!important;gap:8px!important}.toprow>*{min-width:0!important}
.oppsw,.oppsw .form,.oppsw fieldset{padding:0!important;border:0!important;background:none!important;box-shadow:none!important;min-width:0!important;width:auto!important;flex:0 0 auto!important}
.oppsw .wrap{flex-wrap:nowrap!important;gap:0!important;background:#1b2230;border:1px solid #2c3648;border-radius:10px;padding:2px!important;width:auto!important}
.oppsw label{margin:0!important;padding:5px 16px!important;border-radius:8px!important;background:transparent!important;border:0!important;cursor:pointer;box-shadow:none!important}
.oppsw label span{font-size:14px!important;font-weight:800!important;letter-spacing:.04em;color:#9aa4b2!important;white-space:nowrap}
.oppsw label input{display:none!important}
.oppsw label.selected,.oppsw label:has(input:checked){background:#ea580c!important}
.oppsw label.selected span,.oppsw label:has(input:checked) span{color:#fff!important}
.pv p{margin:0!important}
.mapimg{max-height:330px}.mapimg img{max-height:300px!important;object-fit:contain}
.mapimg .image-container,.mapimg button{height:auto!important}
.msg p{margin:2px 0!important;font-size:13px}
@media (max-width:700px){.ctl input[type=number],.ctl .reset-button,.ctl button.reset{display:none!important}.ctl input[type=range]{margin:0!important}.ctl .block{padding:2px 6px!important}.sbar{font-size:11px;padding:2px 6px}.sbar .sc:nth-child(n+6){display:none}.strip{padding:0}.ctl label span{white-space:nowrap}.mapimg img{max-height:130px!important}.mapimg{max-height:150px}.strip span{display:none}}
"""
THEME = gr.themes.Base(primary_hue="orange", neutral_hue="slate", font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"], text_size="sm", spacing_size="sm", radius_size="sm").set(
    body_background_fill_dark="#0f141c", block_background_fill_dark="#161c28", block_border_color_dark="#2c3648", block_shadow="none", block_label_background_fill_dark="transparent")
with gr.Blocks(title="Agent Armageddon: play against the model", theme=THEME, css=CSS, fill_width=True, js="() => {document.body.classList.add('dark')}") as demo:
    with gr.Row(elem_classes="toprow"):
        gr.HTML("<div class='strip' style='flex:1 1 auto'><b>Agent Armageddon</b><span>Walk, jump, shoot. Both sides move at once. 25 rounds, lower the opponent's HP to 0 or end with more HP.</span></div>")
        opp = gr.Radio([("\U0001F916 VS BOT", "VS BOT"), ("\U0001F9E0 VS LLM", "VS LLM")], value=OPP_LABELS[0], show_label=False, container=False, elem_classes="oppsw", scale=0, min_width=200)
    state = gr.State(None)
    status = gr.HTML()
    with gr.Row(equal_height=False):
        with gr.Column(scale=16, min_width=300):
            img = gr.Image(show_label=False, type="pil", interactive=False, elem_classes="mapimg", show_download_button=False, show_fullscreen_button=False)
            readout = gr.Markdown(elem_classes="msg pv")
            outcome = gr.Markdown(elem_classes="msg")
        with gr.Column(scale=10, min_width=300, elem_classes="ctl"):
            with gr.Row():
                kind = gr.Dropdown(["random"] + flow.KIND_CHOICES, value="random", label="Map type", scale=3)
                seat = gr.Radio(["A", "B"], value="A", label="Seat", scale=2)
                newb = gr.Button("New match", variant="secondary", scale=1)
            with gr.Row():
                weapon = gr.Radio(WEAPONS, value="bazooka", label="Weapon")
                jump = gr.Radio(["none", "left", "right"], value="none", label="Jump")
            with gr.Row():
                walk = gr.Slider(-12, 12, value=0, step=1, label="Walk (- = left)")
                fuse = gr.Slider(1, 5, value=3, step=1, label="Fuse (s)", visible=False)
            with gr.Row():
                angle = gr.Slider(0, 180, value=45, step=1, label="Angle (90 = up)")
                power = gr.Slider(1, 100, value=60, step=1, label="Power")
            with gr.Row():
                friendly = gr.Checkbox(True, label="Friendly mode (AI only: model may skip a bad round)", visible=False)
                move_first = gr.Checkbox(True, label="Move before shooting")
            fireb = gr.Button(FIRE_BOT, variant="primary", elem_classes="firebtn")
        with gr.Column(scale=0, min_width=260, elem_classes="hdrcol"):
            gr.HTML(HDR_HTML)
    with gr.Accordion("Model system prompt", open=False):
        gr.Markdown(INTRO); prompt_box = gr.Textbox(lines=16, show_label=False, interactive=False)
    with gr.Accordion("Model reply", open=False):
        info = gr.Markdown(); reply = gr.Textbox(lines=10, show_label=False, interactive=False)
    with gr.Accordion("Log", open=False): log = gr.Textbox(lines=6, max_lines=6, show_label=False, interactive=False)
    gr.Markdown(FOOT)
    outs = [state, img, status, outcome, reply, log, info]
    ctl_in = [state, walk, jump, weapon, angle, power, fuse, move_first]
    def _aim(*a): return aim(*a[:-1], not a[-1])   # checkbox = move before shooting; engine field shoot_first is its inverse
    for c in (walk, angle, power, fuse): c.release(_aim, ctl_in, [img, readout], show_progress="hidden", trigger_mode="always_last", queue=False)
    for c in (jump, move_first): c.change(_aim, ctl_in, [img, readout], show_progress="hidden", trigger_mode="always_last", queue=False)
    weapon.change(_aim, ctl_in, [img, readout], api_name="aim", show_progress="hidden", trigger_mode="always_last", queue=False)
    weapon.change(lambda w: gr.update(visible=w == "grenade"), weapon, fuse)
    newb.click(new_match, [kind, seat, friendly, opp], outs).then(lambda: True, None, move_first, queue=False).then(prompt_preview, state, prompt_box).then(_aim, ctl_in, [img, readout], show_progress="hidden", queue=False)
    def fire_ui(sess, walk, jump, weapon, angle, power, fuse, move_before, friendly, opp_choice=OPP_LABELS[0]):
        return fire(sess, walk, jump, weapon, angle, power, fuse, not move_before, friendly, opp_choice)
    fireb.click(lambda o: "Model is thinking (a reply takes about 15 to 30 s)..." if OPPS[o] == "ai" else "", opp, outcome, queue=False).then(fire_ui, api_name="fire", inputs=[state, walk, jump, weapon, angle, power, fuse, move_first, friendly, opp], outputs=outs).then(prompt_preview, state, prompt_box).then(_aim, ctl_in, [img, readout], show_progress="hidden", queue=False)
    def _opp_change(o, s, fr):
        ai = OPPS[o] == "ai"
        if s and not s.get("end"): s["opp"] = OPPS[o]
        return s, gr.update(visible=ai), gr.update(value=FIRE_AI if ai else FIRE_BOT)
    opp.change(_opp_change, [opp, state, friendly], [state, friendly, fireb], queue=False)
    demo.load(new_match, [kind, seat, friendly, opp], outputs=outs).then(prompt_preview, state, prompt_box).then(_aim, ctl_in, [img, readout], show_progress="hidden", queue=False)

if __name__ == "__main__":
    demo.queue(max_size=20).launch(server_name="0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1", server_port=int(os.environ.get("PORT", "7860")))
