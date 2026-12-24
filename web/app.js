import * as ui from './components.js';

const $ = (s) => document.querySelector(s);
const main = $('#main'),
  dialog = $('#sheet');
const { esc, act, ib, footer } = ui;
let ctx = null,
  page = 'today',
  busy = false,
  study = null,
  traceId = '',
  diaryDay = '',
  draft = '',
  timer;
const library = {};
let suite = '',
  record = 0,
  ordinal = 0;
async function archive(source, id = 0, step = 0) {
  if (!Object.hasOwn(library, source)) library[source] = await request('/examples/' + source + '.json');
  suite = source;
  record = id;
  ordinal = step;
  return draw();
}
const initialLab = {
  profile: 'low', activity: 'walk', score: 2, q2: 2, q3: 3, q5: 2, q6_7: 2, q6_6: 3, snapshot: null,
};
const lab = {
  ...initialLab,
  situation: 'first',
  scheme: 'group',
  all: false,
  metric: 'brier',
  model: 'residual_Q1_28_day',
  threshold: 0.4,
};
const route = () => (Object.hasOwn(ui.pages, location.hash.slice(1)) ? location.hash.slice(1) : 'today');

function toast(value) {
  const el = $('#toast');
  el.textContent = value;
  el.hidden = false;
  clearTimeout(timer);
  timer = setTimeout(() => (el.hidden = true), 4400);
}

function sheet(title, body) {
  dialog.innerHTML = `<div class="sheet-head row"><h2 id="sheet-title">${esc(title)}</h2>${ib('close', 'close', '关闭')}</div><div class="sheet-body">${body}</div>`;
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
  dialog.querySelector('.sheet-body').scrollTop = 0;
  if ($('#arrange')) adjustFields();
}
const close = () => {
  if (dialog.open) dialog.close();
  dialog.innerHTML = '';
};
const confirmed = (title, text, tag, arg = '', button = '确认') =>
  sheet(
    title,
    `<p>${esc(text)}</p><div class="formfoot">${act('close', '取消', 'secondary')}${act(tag, button, 'primary', arg)}</div>`,
  );
const screens = () => window.matchMedia('(max-width: 850px)').matches;
function scrollChat() {
  const el = $('#messages');
  if (el) el.scrollTop = el.scrollHeight;
}

async function request(url, payload) {
  const opts = { headers: { 'X-CampusPause': '1' }, credentials: 'same-origin', cache: 'no-store' };
  if (payload) {
    opts.method = 'POST';
    opts.body = JSON.stringify(payload);
    opts.headers['Content-Type'] = 'application/json';
  }
  const result = await fetch(url, opts);
  const data = await result.json();
  if (!result.ok) throw Object.assign(new Error(data.error || '操作未完成'), { status: result.status });
  return data;
}
const load = (space) => request('/api/state?space=' + space);
async function draw(top = false) {
  if (!ctx) return;
  page = route();
  if (page === 'study' && !study) {
    study = await request('/study.json');
    if (route() !== 'study') return;
  }
  ui.header(ctx, page);
  const render = {
    today: () => ui.today(ctx, draft),
    diary: () => ui.diaryPage(ctx, diaryDay),
    logs: () => (suite ? ui.archivePage(library[suite], suite, record, ordinal) : ui.logPage(ctx, traceId)),
    study: () => ui.studyPage(ctx, study, lab),
  };
  main.className = 'wrap page-' + page;
  main.innerHTML = render[page]();
  scrollChat();
  if (top) window.scrollTo(0, 0);
}
async function go(target) {
  close();
  if (route() === target) await draw(true);
  else location.hash = target;
}
async function command(op, args = {}) {
  const updated = await request('/api/change', { op, revision: ctx.revision, space: ctx.space, ...args });
  ctx = updated;
  return ctx;
}
async function update(op, args, notice, after) {
  await command(op, args);
  close();
  if (op === 'chat' || op === 'new' || op === 'example' || op === 'arrange' || op === 'erase') draft = '';
  if (op === 'new' || op === 'erase' || op === 'example') traceId = diaryDay = '';
  await draw();
  if (notice) toast(notice);
  if (after) await after();
}

async function task(fn) {
  if (busy) return;
  busy = true;
  document.body.setAttribute('aria-busy', 'true');
  const delay = setTimeout(() => {
    if ($('#messages') && !dialog.open) {
      $('#messages').insertAdjacentHTML(
        'beforeend',
        '<div class="working" id="working">正在核对时间和条件…</div>',
      );
      scrollChat();
    }
    document.body.classList.add('pending');
  }, 250);
  try {
    await fn();
  } catch (e) {
    if (e.status === 409) {
      close();
      ctx = await load(ctx.space);
      await draw();
    }
    const msg = e.status ? e.message : '连接中断，请检查本机服务并刷新页面。';
    if (dialog.open) {
      dialog.querySelector('.error')?.remove();
      dialog
        .querySelector('.sheet-body')
        .insertAdjacentHTML('afterbegin', `<div class="error" role="alert">${esc(msg)}</div>`);
      dialog.querySelector('.sheet-body').scrollTop = 0;
    } else toast(msg);
  } finally {
    busy = false;
    clearTimeout(delay);
    document.body.classList.remove('pending');
    document.body.removeAttribute('aria-busy');
    $('#working')?.remove();
  }
}

async function say(text) {
  if (!text.trim()) return;
  await update('chat', { text }, '', async () => {
    const last = ctx.turns.at(-1);
    $('#updates').textContent = last.reply;
    if (last.kind === 'diary' && last.draft) sheet('核对日记草稿', ui.diaryDraft(ctx, last.draft));
    else if (last.kind === 'confirm' && ctx.current)
      sheet('核对活动反馈', ui.feedbackForm(ui.activeTurn(ctx), last.reason));
    else if (page === 'today' && !screens()) $('#question')?.focus({ preventScroll: true });
  });
}
function adjustFields() {
  const form = $('#arrange'),
    k = form.elements.activity.value;
  const title = $('.custom-title');
  title.hidden = k !== 'custom';
  form.elements.custom_title.required = k === 'custom';
  $('.pool-status').hidden = k !== 'swim';
  const d = {
    swim: [40, 20, 30],
    walk: [null, 10, 0],
    auto: [null, null, null],
    rest: [15, 0, 0],
    study: [25, 0, 0],
    review: [10, 0, 0],
    pause: [5, 0, 0],
    custom: [25, 0, 0],
    run: [20, 10, 10],
    gym: [30, 10, 15],
    badminton: [30, 10, 10],
    basketball: [30, 10, 10],
    meal: [25, 10, 0],
    coffee: [15, 10, 0],
    cycle: [25, 10, 5],
    chat: [15, 0, 0],
    read: [20, 0, 0],
    stretch: [10, 0, 0],
    music: [10, 0, 0],
  }[k];
  for (const [i, key] of ['duration', 'travel', 'prep'].entries()) {
    const el = form.elements[key];
    el.placeholder = d[i] == null ? (k === 'walk' ? '10 或 20' : '自动') : '默认 ' + d[i];
    el.disabled = k === 'auto';
  }
  $('#estimate').textContent =
    k === 'auto'
      ? '自动选择时按各项活动的默认时长和开销计算。'
      : k === 'walk'
        ? '时长留空会比较大圈与小圈。填入时长则按你的指定时长安排。'
        : k === 'study' || k === 'read'
          ? `时长留空会比较 10 分钟短版和 ${d[0]} 分钟常规版。填入时长则按指定时长安排。`
          : '留空按默认分钟数计算。可填 0 表示没有往返或准备开销。';
}
function download() {
  const blob = new Blob([JSON.stringify(ui.exportLog(ctx), null, 2)], { type: 'application/json' });
  const href = URL.createObjectURL(blob),
    a = document.createElement('a');
  a.href = href;
  a.download = `campuspause-${ctx.space}-events.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(href), 5000);
}
async function changeSpace(arg) {
  if (ctx.space === arg) return;
  ctx = await load(arg);
  suite = traceId = diaryDay = draft = '';
  await draw(true);
}
function compareSample({ profile, activity, score: q4, q2, q3, q5, q6_7, q6_6 }) {
  return request('/api/compare', { profile, activity, q4, q2, q3, q5, q6_7, q6_6 });
}
async function click(id, arg) {
  const current = ui.activeTurn(ctx),
    t = ctx.turns.find((r) => r.id === arg);
  switch (id) {
    case 'space':
      return changeSpace(arg);
    case 'close':
      return close();
    case 'settings':
      return sheet('设置与隐私', ui.settings(ctx));
    case 'examples':
      return sheet('选择体验示例', ui.exampleList());
    case 'example':
      return update('example', { name: arg }, '已载入虚构示例');
    case 'new':
      return update('new', {}, '已开启新对话，保留日记与反馈', () => $('#question')?.focus());
    case 'say':
      return say(arg);
    case 'jump':
      return $('#current-plan')?.scrollIntoView({ block: 'start', behavior: 'smooth' });
    case 'form':
      return sheet('填写活动条件', ui.formFields(ctx));
    case 'feedback':
      if (current) return sheet('反馈执行情况', ui.feedbackForm(current, arg));
      break;
    case 'timeline':
      if (current) return sheet('逐段时间', ui.timeline(current));
      break;
    case 'why':
      if (current) return sheet('安排依据', ui.why(current));
      break;
    case 'backup':
      if (current?.plan.backup) return sheet('改选备选活动', ui.formFields(ctx, current.plan.backup));
      break;
    case 'energy':
      return sheet('全天低精力概率', ui.energyDetails(ctx, t));
    case 'weather':
      return sheet('逐小时天气', ui.weatherDetails(ctx, t));
    case 'trace':
      return sheet('这一轮的调用记录', ui.traceDetail(t));
    case 'chooseTrace':
      traceId = arg;
      await draw();
      if (screens()) $('.log-layout>.padded').scrollIntoView({ block: 'start' });
      break;
    case 'export':
      return download();
    case 'archive':
      return archive('offline_v2');
    case 'reviewStep':
      return archive(suite, record, Number(arg));
    case 'backToLive':
      suite = '';
      return draw();
    case 'fixedCase':
      return archive('retest', 0, 1);
    case 'draft':
      if (t?.draft) return sheet('核对日记草稿', ui.diaryDraft(ctx, t.draft));
      break;
    case 'day':
      diaryDay = arg;
      await draw();
      if (screens()) $('#editor').scrollIntoView({ block: 'start' });
      break;
    case 'predict':
      if (ctx.settings.mode === 'off') return sheet('开启预测', ui.settings(ctx));
      await say(ctx.diary.some((v) => v.day === ctx.day) ? '看看明天的精力预测' : '看看今天的精力预测');
      return sheet('日记预测', ui.energyDetails(ctx, ctx.turns.at(-1)));
    case 'delete':
      return confirmed(
        '删除这天的回顾',
        '将删除 ' + arg + ' 的日记，并使当前安排失效。',
        'doDelete',
        arg,
        '确认删除',
      );
    case 'doDelete':
      return update('delete_entry', { day: arg }, '已删除这天的回顾');
    case 'erase':
      return confirmed(
        '清空个人数据',
        '删除此浏览器对应的本机日记、反馈及当前会话。这项操作无法撤销。',
        'doErase',
        '',
        '确认清空',
      );
    case 'doErase':
      return update('erase', { confirmed: true }, '已清空个人空间');
    case 'diary':
    case 'study':
    case 'today':
      return go(id);
    case 'compareReading': {
      // Fixed example only. Never pass the current workspace's diary into this endpoint.
      const sample = { ...initialLab, activity: 'read', score: 3, q5: 3, situation: 'first' };
      sample.snapshot = await compareSample(sample);
      Object.assign(lab, sample);
      return go('study');
    }
    case 'resetInputs':
      Object.assign(lab, initialLab, { situation: 'first' });
      return draw();
    case 'allModels':
      lab.all = !lab.all;
      return draw();
    case 'threshold':
      lab.threshold = Number(arg);
      return draw();
  }
}

async function sendForm(form) {
  const el = form.elements,
    f = Object.fromEntries(new FormData(form));
  switch (form.id) {
    case 'composer':
      return say(f.text);
    case 'arrange':
      for (const key of ['duration', 'prep', 'travel', 'buffer']) {
        if (f[key]) f[key] = Number(f[key]);
        else delete f[key];
      }
      if (f.activity !== 'custom') delete f.custom_title;
      if (!f.alternative || f.alternative === f.activity) delete f.alternative;
      if (f.activity !== 'swim') delete f.pool;
      return update('arrange', { facts: f }, '', () => go('today'));
    case 'diary':
      for (const k of Object.keys(f)) {
        if (!f[k]) delete f[k];
        else if (k !== 'day') f[k] = Number(f[k]);
      }
      diaryDay = f.day;
      return update('entry', { row: f }, '回顾已保存。重新安排可使用新记录。');
    case 'feedback':
      return update('feedback', { ...f, confirmed: true }, '已记录反馈');
    case 'settings': {
      const remember = el.remember?.checked;
      const values = { city: f.city, source: f.source, mode: f.mode, online: el.online.checked };
      await command('settings', { values });
      if (remember !== undefined && ctx.remember !== remember)
        await command('remember', { enabled: remember });
      close();
      await draw();
      if (page === 'today' && ctx.facts.start && ctx.facts.end && !ctx.current) {
        sheet(
          '设置已保存',
          `<p>原安排已失效。可以用新设置重新计算这段空档。</p><div class="formfoot">${act('close', '暂不计算', 'secondary')}${act('say', '重新计算', 'primary', '请按刚才的条件重新安排。')}</div>`,
        );
      } else toast('设置已保存');
      break;
    }
  }
}

document.addEventListener('click', (e) => {
  const button = e.target.closest('[data-act]');
  if (button && !button.disabled) {
    if (button.dataset.act === 'close') close();
    else task(() => click(button.dataset.act, button.dataset.arg));
  }
});
document.addEventListener('input', (e) => {
  if (e.target.id === 'question') draft = e.target.value;
});
document.addEventListener('change', (e) => {
  const el = e.target;
  if (el.form?.id === 'arrange' && el.name === 'activity') {
    for (const k of ['duration', 'prep', 'travel']) el.form.elements[k].value = '';
    adjustFields();
  } else if (el.form?.id === 'diary' && el.name === 'day' && el.value && el.validity.valid) {
    diaryDay = el.value;
    task(draw);
  } else if (el.closest('.archive-select')) {
    if (el.name === 'suite') task(() => archive(el.value));
    if (el.name === 'sample') task(() => archive(suite, Number(el.value)));
  } else if (page === 'study' && el.closest('.lab') && Object.hasOwn(lab, el.name)) {
    task(async () => {
      const trial = {
        ...lab,
        [el.name]: ['score', 'q2', 'q3', 'q5', 'q6_6', 'q6_7'].includes(el.name)
          ? Number(el.value)
          : el.value,
      };
      if (Object.hasOwn(initialLab, el.name)) trial.snapshot = await compareSample(trial);
      Object.assign(lab, trial);
      await draw();
      document.querySelector(`.lab [name="${el.name}"]`)?.focus({ preventScroll: true });
    });
  }
});
document.addEventListener('submit', (e) => {
  e.preventDefault();
  task(() => sendForm(e.target));
});
document.addEventListener('keydown', (e) => {
  if (e.target.id === 'question' && !e.isComposing && e.key === 'Enter' && !e.shiftKey && e.keyCode !== 229) {
    e.preventDefault();
    e.target.form.requestSubmit();
  }
});
dialog.addEventListener('click', (e) => {
  if (e.target === dialog) {
    const r = dialog.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) close();
  }
});
dialog.addEventListener('cancel', (e) => {
  e.preventDefault();
  close();
});
window.addEventListener('hashchange', () => {
  close();
  $('#toast').hidden = true;
  suite = '';
  draw(true);
});
window.addEventListener('pageshow', (e) => {
  if (e.persisted) location.reload();
});
async function start() {
  try {
    ctx = await load('demo');
    await draw();
  } catch (e) {
    main.innerHTML =
      '<section class="card padded"><h2>暂时无法打开本机助手</h2><p>请确认本机服务正在运行、浏览器允许本地 Cookie，并重新打开启动时显示的网址。</p><a href="/">重新连接</a></section>';
    console.error(e.message);
  }
}
start();
