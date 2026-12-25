import { useEffect, useRef, useState } from "react";
import * as api from "./api";
import type { Brains, FlagInfo, FlagState, Health, Status, Summary } from "./brain";
import { SUBSTANCE, SUBSTANCE_HINT, bioTime, hourText } from "./brain";

// ---- химия и состояние: то, что наведением не увидишь ----

export function Chemistry({ status }: { status: Status }) {
  return (
    <div className="panel">
      <dl className="state">
        <div className="kv"><dt>состояние</dt><dd>{status.asleep ? "спит (VLPO > LC)" : "бодрствует"}</dd></div>
        <div className="kv"><dt>время суток</dt><dd>{hourText(status.hour ?? 0)}</dd></div>
        <div className="kv"><dt>прожито</dt><dd>{bioTime(status.timeMs ?? 0)}</dd></div>
      </dl>
      <p className="muted">
        Уровень — спайков на клетку ядра за время выведения; занятость рецепторов — уровень / (уровень + полунасыщение).
        Аденозин копится наяву и вымывается во сне.
      </p>
      <table className="grid">
        <thead><tr><th>вещество</th><th title="доля занятых рецепторов: 0 — пусто, 1 — всё занято">занятость рецепторов</th><th title="занятость наяву в покое — от частоты ядра по записям">в покое</th><th title="спайков на клетку ядра за время выведения">уровень</th></tr></thead>
        <tbody>
          {(status.chemistry ?? []).map((c) => (
            <tr key={c.name}>
              <td><span className="hint" title={SUBSTANCE_HINT[c.name]}>{SUBSTANCE[c.name] ?? c.name}</span></td>
              <td><span className="bar"><span style={{ width: `${c.occupancy * 100}%` }} /></span> {c.occupancy.toFixed(2)}</td>
              <td>{c.rest === null ? "—" : c.rest.toFixed(2)}</td>
              <td>{c.level.toPrecision(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <dl className="explain">
        {(status.chemistry ?? []).map((c) => (
          <div key={c.name}><dt>{SUBSTANCE[c.name] ?? c.name}</dt><dd>{SUBSTANCE_HINT[c.name] ?? ""}</dd></div>
        ))}
      </dl>
    </div>
  );
}

// ---- разговор через мир ----

export interface Entry {
  id: number;
  who: "you" | "brain" | "info";
  text: string;
}

export interface WorldScreen {
  line: string;
  gaze: number;
  pointer: number | null;
}

export function Conversation({ face, entries, screen, typing, busy, onSay, thoughts }: {
  face: React.ReactNode;
  thoughts: React.ReactNode;
  entries: Entry[];
  screen: WorldScreen;
  typing: string;
  busy: string | null;
  onSay: (text: string) => void;
}) {
  const [text, setText] = useState("");
  const log = useRef<HTMLDivElement>(null);
  useEffect(() => {
    log.current?.scrollTo({ top: log.current.scrollHeight });
  }, [entries, typing]);
  // Экран мира: ~7 px на букву (шрифт 12 px) — взгляд и указка в буквах.
  const PX = 7;

  return (
    <div className="panel conversation">
      {face}
      <div className="world" title="Экран мира: что видит глаз; ▲ — точка взгляда, ● — указка учителя">
        <div className="world-line">{screen.line || " "}</div>
        <div className="world-marks">
          <span className="gaze" style={{ left: `${(screen.gaze / PX) * 0.6}em` }}>▲</span>
          {screen.pointer !== null && <span className="pointer" style={{ left: `${(screen.pointer / PX) * 0.6}em` }}>●</span>}
        </div>
      </div>
      <div className="log" ref={log}>
        {entries.length === 0 && <>
          <p className="muted">Напиши реплику — она появится на экране мира, мозг посмотрит на неё глазом и ответит рукой.</p>
          <p className="muted"><strong>Разговора пока нет.</strong> Рука печатает шум: залпы моторного таламуса (VA) жмут клавиши и на
            пустом экране. Глаз не ведёт взгляд по строке — видит только первые буквы. С флагами «E→E руки», «детектор совпадений» и
            «выключить ток VA» (одна проверка) шума нет, но мозг молчит. Что уже работает — в README («Состояние»).</p>
        </>}
        {entries.map((e) => <p key={e.id} className={`line line-${e.who}`}>{e.text}</p>)}
        {typing && <p className="line line-brain typing">{typing}</p>}
      </div>
      <details className="thoughts-box">
        <summary>Мысли — что печатает рука и из чего выбирает</summary>
        {thoughts}
      </details>
      <form
        className="say"
        onSubmit={(event) => {
          event.preventDefault();
          if (!text.trim()) return;
          onSay(text.trim());
          setText("");
        }}
      >
        <input value={text} onChange={(e) => setText(e.target.value)} placeholder={busy ? `мозг занят: ${busy}` : "реплика"} />
        <button type="submit" disabled={!text.trim()} title="показать реплику на экране мира; мозг читает её и печатает ответ, пока не замолчит на 2 с (не дольше 10 с своей жизни)">Сказать</button>
        {/* Прервать ответ или урок: мозг дочитывает текущее окно (~0.1 с жизни мозга) и останавливается. */}
        {busy && <button type="button" className="stop" onClick={() => api.stop()} title="прервать ответ, урок или развитие">Стоп</button>}
      </form>
    </div>
  );
}

// ---- меню команд ----

export interface MenuActions {
  info: (text: string) => void;
  report: (title: string, node: React.ReactNode) => void;
  choose: () => void;
}

function Lessons({ actions }: { actions: MenuActions }) {
  const [n, setN] = useState(50);
  const [first, setFirst] = useState(1);
  const [last, setLast] = useState(7);
  const [text, setText] = useState("");
  const run = (kind: string, extra: { text?: string; first?: number; last?: number } = {}) => {
    actions.info(`урок «${kind}» начат`);
    api.lesson(kind, n, extra).then((r) => actions.info(r.text)).catch((e) => actions.info(`Ошибка: ${(e as Error).message}`));
  };
  return (
    <div className="menu-group">
      <h4>Уроки (учитель мира)</h4>
      <label className="inline">повторов <input type="number" min={1} value={n} onChange={(e) => setN(Number(e.target.value))} /></label>
      <div className="buttons">
        <button type="button" onClick={() => run("letters")} title="буква на экране, указка под ней">Азбука</button>
        <button type="button" onClick={() => run("babble")} title="пустой экран, рука нажимает сама, нажатое видно">Лепет руки</button>
        <button type="button" onClick={() => run("copy")} title="учитель пишет букву, мозг печатает, верно — сладкое">Копирование букв</button>
      </div>
      <div className="buttons">
        <label className="inline">курс с <input type="number" min={1} max={7} value={first} onChange={(e) => setFirst(Number(e.target.value))} /></label>
        <label className="inline">по <input type="number" min={1} max={7} value={last} onChange={(e) => setLast(Number(e.target.value))} /></label>
        <button type="button" onClick={() => run("course", { first, last })} title="data/learning/course: азбука → слоги → слова → фразы → факты → вопросы; повторов — кругов. Мозг со словами читает уроки со словами (04 фразы, 05 предложения, 06 факты), между предложениями — граница события">Курс</button>
        <button type="button" onClick={() => run("lexicon")} title="флаг «словарь NEMO»: мир называет случайную пару «предмет действие» из 50 первых слов (data/learning/lexicon/words50.txt), повторов — предложений (~900 до 50 слов); итог — сколько слов мозг называет по значению">Словарь</button>
        <button type="button" onClick={() => run("overhear")} title="флаг «себя в словаре»: мама и папа говорят друг с другом и с ребёнком — словарь учит «я/ты» и имя; повторов — фраз (~600). В чате «как тебя зовут» — ответ о себе">Разговоры</button>
      </div>
      <textarea rows={3} value={text} placeholder="текст: мозг прочитает его по словам и запомнит (в порту 32 слова)" onChange={(e) => setText(e.target.value)} />
      <div className="buttons">
        <button type="button" disabled={!text.trim()} onClick={() => run("read", { text })} title="мозг с глазом: учитель показывает текст по словам с указкой; мозг со словами: слышит текст слово за словом и запоминает, между предложениями — граница события">Прочитать текст</button>
        <label className="file">
          из файла
          <input type="file" accept=".txt,.md" onChange={(e) => e.target.files?.[0]?.text().then(setText)} />
        </label>
      </div>
    </div>
  );
}

// Сценарии: что мозг уже умеет показать (docs/CHAT_PLAN.md, шаг 0).
const LETTERS = "абвгдежзик";

function Scenarios({ actions }: { actions: MenuActions }) {
  const [letter, setLetter] = useState("б");
  const [right, setRight] = useState("б");
  const correct = () => {
    actions.info(`нет, это буква «${right}»: показ «${letter}», учитель зажигает группу «${right}», путь V1 → буквы учится`);
    api
      .correctLetter(letter, right)
      .then((r) => actions.info(`исправлено: веса пути изменились на ${(r.changed * 100).toFixed(2)}% — кора учится медленно, с одного раза не запомнит (нужны десятки показов; с одного раза — гиппокамп, шаг 5 плана)`))
      .catch((e) => actions.info(`Ошибка: ${(e as Error).message}`));
  };
  const [phrase, setPhrase] = useState("ВГА");
  const [repeating, setRepeating] = useState(false);
  const phraseOk = /^[АБВГД]{1,3}$/.test(phrase);
  const repeat = () => {
    setRepeating(true);
    actions.info(`запомни и повтори «${phrase}» — блок E1, ещё не в мозге; считается ~5 мин, мозг живёт дальше`);
    api
      .repeat(phrase)
      .then((r) => {
        const outs = r.said[0].map((w) => w.replace(/·+$/, "") || "(молчит)");
        const right = outs.every((w) => w === r.phrases[0]);
        actions.info(`блок E1: «${r.phrases[0]}» → ${outs.map((w) => `«${w}»`).join(", затем ")}${right ? " — верно оба раза" : " — ошибка"}`
          + (r.leak ? `; во время записи ответ «говорил» в ${r.leak}/${r.leak_windows} окнах (дефект, шаг 4)` : ""));
      })
      .catch((e) => actions.info(`Ошибка: ${(e as Error).message}`))
      .finally(() => setRepeating(false));
  };
  const show = () => {
    actions.info(`покажи букву «${letter}»: 350 мс по центру ямки, взгляд держит учитель`);
    api
      .showLetter(letter)
      .then((r) => {
        const top = Object.entries(r.spikes).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([c, n]) => `${c} ${n}`).join(", ");
        const verdict = r.seen ? `вижу «${r.seen}»${r.seen === r.letter ? " — верно" : " — ошибка"}` : "не вижу (зона букв молчит)";
        actions.info(`${verdict}; спайков у групп: ${top}`);
      })
      .catch((e) => actions.info(`Ошибка: ${(e as Error).message}`));
  };
  return (
    <div className="menu-group">
      <h4>Сценарии</h4>
      <div className="buttons">
        <select value={letter} onChange={(e) => setLetter(e.target.value)} title="буквы, которым учили зону букв рабочего мозга">
          {[...LETTERS].map((c) => <option key={c} value={c}>{c}</option>)}
        </select>
        <button type="button" onClick={show}
                title="буква на экране по центру ямки; ответ — какая из 10 групп клеток зоны букв (по 20 у ямки) выстрелила больше. Только мозг из пресета «working»: у ямки верно ~0.6, случай 0.1">Покажи букву</button>
      </div>
      <div className="buttons">
        <button type="button" onClick={correct}
                title="«нет, это буква …»: та же буква на экране, учитель заставляет стрелять группу названной буквы, правило учёбы пути V1 → буквы включено — одна учебная проба. Кора учится медленно: одно исправление меняет веса на ~0.07%">Нет, это</button>
        <select value={right} onChange={(e) => setRight(e.target.value)} title="какая буква на самом деле">
          {[...LETTERS].map((c) => <option key={c} value={c}>{c}</option>)}
        </select>
      </div>
      <div className="buttons">
        <input value={phrase} maxLength={3} size={4} onChange={(e) => setPhrase(e.target.value.toUpperCase())}
               title="1–3 слова-метки из А Б В Г Д" />
        <button type="button" disabled={!phraseOk || repeating} onClick={repeat}
                title="отдельный блок E1 (счётчик позиции, ячейки слов, ворота базальных ганглиев, реле таламуса), ещё НЕ в мозге: запоминает фразу по словам, по «повтори» выводит её дважды. На 3 зёрнах верно 22/24. Считается ~5 мин на процессоре">{repeating ? "повторяет…" : "Запомни и повтори (блок)"}</button>
      </div>
    </div>
  );
}

function SummaryView({ data }: { data: Summary }) {
  return (
    <>
      <p>{data.neurons.toLocaleString("ru")} нейронов · {data.synapses.toLocaleString("ru")} синапсов · учатся {data.plastic.toLocaleString("ru")} · прожито {bioTime(data.timeMs)}</p>
      <h4>Что выучено по путям</h4>
      <table className="grid">
        <thead><tr><th>путь</th><th>синапсов</th><th>правило</th><th>сильнее</th><th>слабее</th><th>|выучено| ср., мВ</th></tr></thead>
        <tbody>{data.paths.map((p) => <tr key={p.path}><td>{p.path}</td><td>{p.synapses.toLocaleString("ru")}</td><td>{p.modulator}</td><td>{p.stronger}</td><td>{p.weaker}</td><td>{p.learnedPsp.toFixed(4)}</td></tr>)}</tbody>
      </table>
    </>
  );
}

const mark = (hz: number, target: number | null) => {
  if (target === null || target <= 0) return "";
  const r = (hz + 0.5) / (target + 0.5);
  return r < 0.5 ? "мало" : r > 2 ? "много" : "ок";
};

function HealthView({ data }: { data: Health }) {
  return (
    <>
      <p className="muted">Покой {data.ms} мс без входа и без пластичности; цель — записи у бодрствующих (anatomy.RATES_HZ, column_target_hz).</p>
      <h4>Ядра (главные клетки), Гц</h4>
      <table className="grid">
        <thead><tr><th>ядро</th><th>у нас</th><th>запись</th><th /></tr></thead>
        <tbody>{data.nuclei.map((n) => <tr key={n.name} className={`health-${mark(n.hz, n.target)}`}><td title={n.title}>{n.name}</td><td>{n.hz.toFixed(1)}</td><td>{n.target ?? "—"}</td><td>{mark(n.hz, n.target)}</td></tr>)}</tbody>
      </table>
      <h4>Колонки, Гц</h4>
      <table className="grid">
        <thead><tr><th>зона</th><th>слой.тип: у нас / цель</th></tr></thead>
        <tbody>
          {data.columns.map((c) => (
            <tr key={c.name}>
              <td title={c.title}>{c.name}</td>
              <td>{c.layers.map((l) => <span key={l.layer + l.kind} className={`chip health-${mark(l.hz, l.target)}`}>{l.layer}.{l.kind} {l.hz.toFixed(1)}/{l.target ?? "—"}</span>)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}

// ---- флаги мозга (brain/flags.py) ----

const FLAG_STATUS: Record<FlagInfo["status"], string> = {
  debugged: "отлажен",
  partial: "отлажен частично",
  not_debugged: "не отлажен",
  not_data: "не по данным",
};

const FLAG_STAGE: Record<string, string> = {
  bench: "работает на стенде",
  brain: "работает в мозге",
  exam: "прошёл экзамен",
};

function FlagRow({ flag, checked, disabled, onChange }: {
  flag: FlagInfo; checked: boolean; disabled?: boolean; onChange?: (on: boolean) => void;
}) {
  return (
    <label className="toggle flag" title={`${flag.note}\nГде разобран: ${flag.where}`}>
      <input type="checkbox" checked={checked} disabled={disabled || !onChange} onChange={(e) => onChange?.(e.target.checked)} />
      <span>
        {flag.title} <span className={`flag-status ${flag.status}`}>{FLAG_STATUS[flag.status]}</span>
        {flag.replace && <span className="flag-status not_data" title="временная замена настоящего блока мозга">упрощение</span>}
        {flag.stage && <span className={`flag-status ${flag.stage === "exam" ? "debugged" : flag.stage === "brain" ? "partial" : "not_debugged"}`}
          title="стенд → в мозге → экзамен-чат">{FLAG_STAGE[flag.stage]}</span>}
        <small className="muted">{flag.note}</small>
        {flag.replace && <small className="muted">Заменить на: {flag.replace}</small>}
        {flag.removeTest && <small className="muted">Снимет упрощение: {flag.removeTest}</small>}
      </span>
    </label>
  );
}

function BrainFlags({ info }: { info: (text: string) => void }) {
  const [state, setState] = useState<FlagState | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => { api.flagState().then(setState).catch(() => setState(null)); }, []);
  if (!state) return null;
  const toggle = (key: string, on: boolean) => {
    setBusy(true);
    api.setFlag(key, on).then(setState).catch((e) => info(`Ошибка: ${(e as Error).message}`)).finally(() => setBusy(false));
  };
  const simple = state.flags.filter((f) => f.replace);
  const wiring = state.flags.filter((f) => f.kind === "wiring" && !f.replace);
  const runtime = state.flags.filter((f) => f.kind === "runtime" && !f.replace);
  return (
    <div className="menu-group">
      <h4>Флаги</h4>
      <p className="muted">
        Собран: {state.preset ? <>пресет «{state.preset}»</> : "голый мозг"}, зерно {state.seed},{" "}
        {state.neurons.toLocaleString("ru")} нейронов. Проводка — с чем мозг создан (меняется только новым мозгом):
      </p>
      {wiring.map((f) => <FlagRow key={f.key} flag={f} checked={!!f.value} />)}
      {simple.length > 0 && <p className="muted">Упрощения — временные замены настоящих блоков мозга (по кусочкам меняются на настоящую кору); проводочные — только новым мозгом:</p>}
      {simple.map((f) => <FlagRow key={f.key} flag={f} checked={!!f.value} disabled={busy}
                                  onChange={f.kind === "runtime" ? (on) => toggle(f.key, on) : undefined} />)}
      <p className="muted">На ходу (сохраняются с мозгом):</p>
      {runtime.map((f) => <FlagRow key={f.key} flag={f} checked={!!f.value} disabled={busy} onChange={(on) => toggle(f.key, on)} />)}
    </div>
  );
}

const DEVELOP_BUDGET_S = 30;

function DevelopMore({ status, actions }: { status: Status; actions: MenuActions }) {
  const done = status.developDoneS ?? 0;
  const target = status.developTargetS ?? 0;
  const left = Math.max(0, DEVELOP_BUDGET_S - done);
  const developing = !!status.busy && status.busy.startsWith("развитие");
  const [seconds, setSeconds] = useState(Math.min(10, Math.floor(left)) || 1);
  const fail = (e: unknown) => actions.info(`Ошибка: ${(e as Error).message}`);
  if (!status.loaded) return null;
  return (
    <p className="buttons" title="ускоренный гомеостаз — фаза развития: всего не больше 30 с модельного времени на мозг (≈ сутки подстройки). Доразвивать — до обучения: подстройка частот стирает выученные различия клеток">
      развитие: {done.toFixed(0)} из {target > 0 ? target.toFixed(0) : DEVELOP_BUDGET_S} с{" "}
      {developing && <button type="button" onClick={() => api.stop().then(() => actions.info("развитие — на паузу (мозг сохранится)")).catch(fail)}
                             title="остановить развитие: прожитое засчитается, мозг сохранится — продолжить можно позже, и после перезапуска сервера">пауза</button>}
      {!developing && target - done >= 1 && <button type="button" disabled={!!status.busy}
                             onClick={() => { actions.info(`продолжаю развитие с ${done.toFixed(0)} до ${target.toFixed(0)} с…`); api.developContinue().then((r) => actions.info(`развитие: ${r.done} из ${r.target} с`)).catch(fail); }}
                             title="продолжить развитие с того же места до заданного при создании">продолжить развитие</button>}{" "}
      {!developing && target - done < 1 && left >= 1 ? <>
        <input type="number" min={1} max={Math.floor(left)} step={1} value={seconds}
               onChange={(e) => setSeconds(Math.max(1, Math.min(Math.floor(left), Number(e.target.value))))} style={{ width: "4em" }} />{" "}
        <button type="button" disabled={!!status.busy}
                onClick={() => { actions.info(`доразвитие ${seconds} с (модельных)…`); api.developMore(seconds).then((r) => actions.info(`доразвито ${r.developed} с: всего ${r.done} из ${r.budget} с`)).catch(fail); }}>
          доразвить</button>
      </> : !developing && left < 1 ? <span className="muted"> — бюджет исчерпан, дальше медленный гомеостаз</span> : null}
    </p>
  );
}

export function Menu({ status, actions }: { status: Status; actions: MenuActions }) {
  const fail = (e: unknown) => actions.info(`Ошибка: ${(e as Error).message}`);
  return (
    <div className="panel menu">
      <div className="menu-group">
        <h4>Учитель</h4>
        <div className="buttons">
          <button type="button" onClick={() => api.praise(true).then(() => actions.info("сладкое (верно)")).catch(fail)}
                  title="награда: 0.3 с вкуса сладкого — дофамин закрепляет то, что мозг только что делал">Верно — сладкое</button>
          <button type="button" onClick={() => api.praise(false).then(() => actions.info("горькое (неверно)")).catch(fail)}
                  title="наказание: 0.3 с вкуса горького — провал дофамина ослабляет то, что мозг только что делал">Неверно — горькое</button>
          <button type="button" onClick={() => api.stop().then(() => actions.info("остановлено")).catch(fail)} title="прервать ответ, урок или развитие (жизнь в тишине выключается отдельно, флажком ниже)">Стоп</button>
        </div>
      </div>
      <Scenarios actions={actions} />
      <Lessons actions={actions} />
      <div className="menu-group">
        <h4>Наблюдение</h4>
        <div className="buttons">
          <button type="button" onClick={() => api.summary().then((d) => actions.report("Сводка", <SummaryView data={d} />)).catch(fail)} title="сколько клеток и синапсов, сколько их учится и что выучено на каждом пути (вкладка «Отчёт»)">Сводка</button>
          <button type="button" onClick={() => { actions.info("здоровье: мозг в покое 500 мс…"); api.health(500).then((d) => actions.report("Здоровье", <HealthView data={d} />)).catch(fail); }} title="полсекунды покоя без входа и без обучения: частоты ядер и слоёв коры против записей у людей и животных (вкладка «Отчёт»)">Здоровье</button>
        </div>
        <label className="toggle">
          <input type="checkbox" checked={status.live} onChange={(e) => api.setLive(e.target.checked).catch(fail)} />
          жить в тишине (мозг работает и без разговора)
        </label>
        <label className="toggle" title="обычный режим гомеостаза: тот же регулятор, что при развитии, но с биологическим временем — в 2880 раз медленнее (развитие 30 с ≈ сутки подстройки). За сессию сдвиг — доли мВ; ускоренный режим — только развитие при создании">
          <input type="checkbox" checked={!!status.homeostasis} onChange={(e) => api.setHomeostasis(e.target.checked).catch(fail)} />
          медленный гомеостаз (как у живого мозга: часы–сутки){status.loaded && status.homeoShiftMv !== undefined
            ? <span className="muted"> · средний сдвиг фона {status.homeoShiftMv.toFixed(2)} мВ</span> : null}
        </label>
      </div>
      <div className="menu-group">
        <h4>Мозг</h4>
        <div className="buttons">
          <button type="button" onClick={() => api.save().then((r) => actions.info(`сохранено: ${r.brain}`)).catch(fail)} title="записать мозг на диск (~/.brain/brains) со всем выученным">Сохранить</button>
          <button type="button" onClick={actions.choose} title="открыть сохранённый мозг или создать новый (текущий сначала сохраняется)">Другой мозг…</button>
        </div>
        <DevelopMore status={status} actions={actions} />
      </div>
      <BrainFlags info={actions.info} />
    </div>
  );
}

// ---- выбор мозга ----

// Органы мозга (brain/anatomy.ORGAN_AREAS): что строится вместе с центральными зонами.
const ORGANS = [
  { key: "eye", title: "глаз (сетчатка, LGN, V1, буквы, двухолмие)", hint: "зрение: читает реплику с экрана мира" },
  { key: "ear", title: "ухо (слуховой ствол, MGN, A1)", hint: "слух" },
  { key: "hand", title: "рука (карта руки, зона Экснера, мозжечок)", hint: "печатает ответ на клавиатуре мира" },
  { key: "words", title: "порт слов (слово включает популяцию в смысловой коре)", hint: "вход и выход чата словами, без глаза и руки" },
];

// Рабочий мозг чата — как в опытах пути чата (tools/pair_chat_check.py, ROADMAP «Порядок сборки»): голый мозг
// 81 тыс. малыми колонками, только порт слов, зоны пути чата, память пар CA3 → BG → таламус → рот, слышит себя
// с эфферентной копией; развитие 5 с. Открыл форму — сразу «Создать».
const CHAT_NEURONS = 81000;
const CHAT_DEVELOP_S = 5;
const CHAT_FLAGS: Record<string, boolean> = {
  circuit_fp32: true, small_columns: true, chat_chain: true, pair_ca3: true, bg_words: true, bg_hippo: true,
  bg_gpe_snr_diffuse: true, bg_channel_scaling: true, speech_out: true, self_hearing: true, efference_copy: true,
};
const CHAT_ORGANS: Record<string, boolean> = { eye: false, ear: false, hand: false, words: true };

export function Chooser({ brains, onClose, info }: { brains: Brains; onClose?: () => void; info: (text: string) => void }) {
  const [name, setName] = useState("");
  const [neurons, setNeurons] = useState(CHAT_NEURONS);
  // По умолчанию — рабочий мозг чата (голый, CHAT_FLAGS); пресет зрительного пути — выбором в «сборка».
  const [preset, setPreset] = useState<string>("");
  const [preview, setPreview] = useState<{ total: number; min: number } | null>(null);
  const [busy, setBusy] = useState(false);
  const [seed, setSeed] = useState(1);
  // Быстрые сети зон (circuit_fp32) — по умолчанию включены: точность сверена, мозг в 2 раза быстрее.
  const [chosen, setChosen] = useState<Record<string, boolean>>(CHAT_FLAGS);
  // Что включать в мозг (органы, BrainConfig.organs): минимум для чата — порт
  // слов; весь мозг — глаз, ухо, рука и порт слов.
  const [organs, setOrgans] = useState<Record<string, boolean>>(CHAT_ORGANS);
  // Развитие при создании (brain/develop.py): N с гомеостаза на тишине сдвигают
  // фон клеток под собранную анатомию. У пресета — вместо сохранённых сдвигов,
  // которые после правок анатомии ложатся по номеру на чужие клетки.
  // По умолчанию включено: сохранённые сдвиги пресета после роста гиппокампа
  // легли на чужие клетки (буквы 8/20 против 14/20 с развитием, DESIGN 2026-11-23).
  const [develop, setDevelop] = useState(true);
  const [developS, setDevelopS] = useState(CHAT_DEVELOP_S);
  const chatDefaults = () => {
    setPreset(""); setNeurons(CHAT_NEURONS); setChosen(CHAT_FLAGS); setOrgans(CHAT_ORGANS);
    setDevelop(true); setDevelopS(CHAT_DEVELOP_S);
  };
  const chosenOrgans = ORGANS.filter((o) => organs[o.key]).map((o) => o.key);
  const small = !preset && !!chosen.small_columns;
  const flagsShown = brains.flags.filter((f) => !(preset && f.key === "small_columns"));

  useEffect(() => {
    const timer = window.setTimeout(() => api.sizes(neurons, small).then(setPreview).catch(() => setPreview(null)), 250);
    return () => window.clearTimeout(timer);
  }, [neurons, small]);

  const act = (promise: Promise<{ brain: string }>, what: string) => {
    setBusy(true);
    info(`${what}…`);
    promise.then((r) => { info(`мозг: ${r.brain}`); onClose?.(); }).catch((e) => info(`Ошибка: ${(e as Error).message}`)).finally(() => setBusy(false));
  };

  return (
    <div className="chooser">
      <h2>Мозг</h2>
      {onClose && <button type="button" className="close" onClick={onClose} aria-label="закрыть" title="вернуться к текущему мозгу">×</button>}
      <section>
        <h3>Открыть сохранённый</h3>
        {brains.items.length === 0 && <p className="muted">Сохранённых мозгов нового формата нет.</p>}
        <ul className="brains">
          {brains.items.map((b) => (
            <li key={b.name}>
              <button type="button" disabled={busy} onClick={() => act(api.load(b.name), `загружаю ${b.name}`)} title="загрузить этот мозг (текущий сначала сохраняется)">
                <strong>{b.name}</strong>
                <span>{(b.neurons ?? 0).toLocaleString("ru")} нейронов · {b.megabytes} МБ · прожито {bioTime(b.timeMs ?? 0)} · {new Date(b.modified * 1000).toLocaleString("ru")}</span>
              </button>
            </li>
          ))}
        </ul>
      </section>
      <section>
        <h3>Создать новый</h3>
        <form noValidate onSubmit={(e) => {
          e.preventDefault();
          const fl = Object.fromEntries(Object.entries(chosen).filter(([k, v]) => v && !(preset && k === "small_columns")));
          act(api.newBrain(name.trim(), neurons, preset || null, seed, fl, chosenOrgans, develop ? developS : 0),
            `создаю ${name}${develop ? ` (развитие ${developS} с)` : ""}`);
        }}>
          <label>имя <input value={name} onChange={(e) => setName(e.target.value)} placeholder="например, первый" /></label>
          <p><button type="button" onClick={chatDefaults} title="голый мозг 81 тыс., только слова, зоны пути чата, рабочие флаги речи (как в опытах); развитие 5 с">рабочий мозг чата</button></p>
          <label>сборка <select value={preset} onChange={(e) => {
            setPreset(e.target.value);
            const p = brains.presets.find((q) => q.name === e.target.value);
            if (p && !p.seeds.includes(seed)) setSeed(p.seeds[0] ?? 1);
          }}>
            {brains.presets.map((p) => (
              <option key={p.name} value={p.name} disabled={!p.ready}>{p.title}{p.ready ? "" : " — нет файлов"}</option>
            ))}
            <option value="">голый мозг заданного размера</option>
          </select></label>
          {!preset && <label>нейронов <input type="number" min={1} step={10000} value={neurons} onChange={(e) => setNeurons(Number(e.target.value))} /></label>}
          {preset ? (
            <label>зерно <select value={seed} onChange={(e) => setSeed(Number(e.target.value))}>
              {(brains.presets.find((p) => p.name === preset)?.seeds ?? [1]).map((s) => <option key={s} value={s}>{s}</option>)}
            </select></label>
          ) : (
            <label>зерно <input type="number" min={1} step={1} value={seed} onChange={(e) => setSeed(Number(e.target.value))} /></label>
          )}
          {preset ? <p className="muted">Размер — наименьший мозг ({brains.minNeurons.toLocaleString("ru")} нейронов): подгонки посчитаны на нём.
            Файлы пресета в репозитории — для зерна 1.</p> : <p className="muted">
            Ядра получают клетки по данным, остальное делится между колонками коры по их долям — мозг растёт числом клеток в
            колонках. Колонка не меньше {small ? "1 тыс." : "20 тыс."} клеток, минимум — {(small ? brains.minNeuronsSmall : brains.minNeurons).toLocaleString("ru")}.
            {preview && <> Получится <strong>{preview.total.toLocaleString("ru")}</strong> нейронов.</>}
          </p>}
          <fieldset className="flags organs">
            <legend>Что включать в мозг</legend>
            <p>
              <button type="button" onClick={() => setOrgans({ eye: false, ear: false, hand: false, words: true })}
                      title="только то, что нужно для чата: порт слов и центральные зоны (смысловая, лобная, гиппокамп, ганглии)">минимум для чата</button>{" "}
              <button type="button" onClick={() => setOrgans({ eye: true, ear: true, hand: true, words: true })}
                      title="все органы и их зоны">весь мозг</button>
            </p>
            {ORGANS.map((o) => (
              <label key={o.key} className="flag" title={o.hint}>
                <input type="checkbox" checked={!!organs[o.key]} onChange={(e) => setOrgans({ ...organs, [o.key]: e.target.checked })} />
                {" "}{o.title}
              </label>
            ))}
            {preset && !organs.eye && <p className="muted">Пресет подогнан под зрительный путь — без глаза выберите голый мозг.</p>}
            {!organs.eye && <p className="muted">Без глаза мозг живёт и виден на карте; чат словами — с флагами речи (кнопка «рабочий мозг чата»).</p>}
          </fieldset>
          <fieldset className="flags">
            <legend>Развитие</legend>
            <label className="flag" title="ускоренный гомеостаз (только при создании): мозг живёт в тишине, после каждой секунды клетки сдвигают фон к частоте покоя своего типа, потом сдвиг замораживается">
              <input type="checkbox" checked={develop} onChange={(e) => setDevelop(e.target.checked)} />
              {" "}развитие при создании (ускоренный гомеостаз):{" "}
              <input type="number" min={1} max={30} step={5} value={developS} disabled={!develop}
                     onChange={(e) => setDevelopS(Math.max(1, Math.min(30, Number(e.target.value))))} style={{ width: "5em" }} /> с
            </label>
            <p className="muted">
              Секунды — модельные, не реальные: время жизни мозга, а не ожидания. Счёт идёт дольше
              (словесный мозг ~180 тыс. нейронов: 30 с — около 4–5 мин на видеокарте). Подстройка ускорена:
              30 с развития ≈ сутки настоящей (у живого мозга — часы–сутки). Всего не больше 30 с на мозг:
              остаток можно доразвить у готового мозга (меню «Мозг») — до обучения; дальше — медленный гомеостаз.
            </p>
            {develop && preset && <p className="muted">Вместо сохранённых сдвигов пресета — свои, под текущую анатомию.</p>}
          </fieldset>
          <fieldset className="flags">
            <legend>Флаги (по умолчанию — рабочие флаги чата; у пресета зрения — выключить)</legend>
            {flagsShown.map((f) => (
              <FlagRow key={f.key} flag={f} checked={!!chosen[f.key]} onChange={(on) => setChosen({ ...chosen, [f.key]: on })} />
            ))}
          </fieldset>
          <button type="submit" disabled={busy || !name.trim() || chosenOrgans.length === 0 || (!!preset && !organs.eye)} title="собрать новый мозг (по сборке или голый) и сразу сохранить его">Создать</button>
        </form>
      </section>
    </div>
  );
}
