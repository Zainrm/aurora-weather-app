// Google OAuth2 credentials — keep CLIENT_ID/API_KEY here, never hardcode in server
const CLIENT_ID = '441415686256-nrbmcbn0euvq59f4efu8rg35hcf5k0aj.apps.googleusercontent.com';
const API_KEY   = 'AIzaSyD4O812zWvTX9pKeenBHDo1j1_qzapM2hg';
const SCOPES    = 'https://www.googleapis.com/auth/calendar.events.readonly';
const HF_MODEL  = 'openai/gpt-oss-120b:fireworks-ai';
const ML_URL    = 'http://localhost:5000/predict'; // Flask ML service must be running separately
const ICONS     = 'https://cdn.jsdelivr.net/npm/@meteocons/svg@0.1.0/fill/'; // Animated fill SVGs from meteocons v0.1.0

// Shared app state — weather and calendar data used across functions
let tokenClient = null, gapiInited = false, gisInited = false;
let calendarEvents = [], currentWeather = null;
let currentPlace = { name: 'New York', country: 'US', lat: null, lon: null };
let chatHistory = [];

const el   = id => document.getElementById(id);
const post = (url, body) => fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });

function showMsg(msg, type) {
  const b = el('messageBox');
  b.textContent = msg;
  b.style.cssText = type === 'info'
    ? 'background:rgba(191,219,254,.95);color:rgb(30,64,175);border:1px solid rgb(30,64,175);opacity:1;pointer-events:auto'
    : 'background:rgba(254,202,202,.95);color:rgb(153,27,27);border:1px solid rgb(153,27,27);opacity:1;pointer-events:auto';
  setTimeout(() => { b.style.opacity = '0'; b.style.pointerEvents = 'none'; }, 4000);
}

function initTheme() {
  const light = localStorage.getItem('aurora-theme') === 'light';
  if (light) document.body.classList.add('light-theme');
  updateThemeIcon(light);
}
function toggleTheme() {
  const light = document.body.classList.toggle('light-theme');
  localStorage.setItem('aurora-theme', light ? 'light' : 'dark');
  updateThemeIcon(light);
}
function updateThemeIcon(light) {
  const i = el('theme-icon');
  i.dataset.lucide = light ? 'moon' : 'sun';
  i.className = light ? 'w-5 h-5 text-indigo-600' : 'w-5 h-5 text-yellow-300';
  if (window.lucide?.createIcons) lucide.createIcons();
}

function positionSearch() {
  const s = el('searchContainer');
  if (!s) return;
  // Pin it consistently below the theme toggle button
  const toggleBottom = el('theme-toggle')?.getBoundingClientRect().bottom ?? 48;
  s.style.top = (window.scrollY + toggleBottom + 8) + 'px';
}

// Day/night icon selection — affects which icon variant is picked
function isDaytime() { const h = new Date().getHours(); return h >= 6 && h < 20; }
const DN = () => isDaytime() ? 'day' : 'night';

function iconFromDesc(d) {
  d = (d || '').toLowerCase();
  const dn = DN();
  if (d.includes('thunder'))                        return ICONS + `thunderstorms-${dn}-rain.svg`;
  if (d.includes('heavy rain') || d.includes('shower')) return ICONS + `overcast-${dn}-rain.svg`;
  if (d.includes('rain'))                           return ICONS + `partly-cloudy-${dn}-rain.svg`;
  if (d.includes('drizzle'))                        return ICONS + `partly-cloudy-${dn}-drizzle.svg`;
  if (d.includes('snow'))                           return ICONS + `partly-cloudy-${dn}-snow.svg`;
  if (d.includes('sleet'))                          return ICONS + `partly-cloudy-${dn}-sleet.svg`;
  if (d.includes('hail'))                           return ICONS + `overcast-${dn}-hail.svg`;
  if (d.includes('mist'))                           return ICONS + 'mist.svg';
  if (d.includes('fog'))                            return ICONS + `fog-${dn}.svg`;
  if (d.includes('haze'))                           return ICONS + `haze-${dn}.svg`;
  if (d.includes('smoke'))                          return ICONS + 'smoke.svg';
  if (d.includes('dust') || d.includes('sand'))     return ICONS + `dust-${dn}.svg`;
  if (d.includes('overcast'))                       return ICONS + 'overcast.svg';
  if (d.includes('broken') || d.includes('scattered')) return ICONS + `partly-cloudy-${dn}.svg`;
  if (d.includes('few cloud') || d.includes('cloud'))   return ICONS + `partly-cloudy-${dn}.svg`;
  if (d.includes('clear') || d.includes('sunny'))   return ICONS + `clear-${dn}.svg`;
  return ICONS + `partly-cloudy-${dn}.svg`;
}

function iconFromCode(c) {
  c = parseInt(c) || 2;
  const dn = DN();
  if (c === 0)                        return ICONS + `clear-${dn}.svg`;
  if (c === 1)                        return ICONS + `mostly-clear-${dn}.svg`;
  if (c === 2)                        return ICONS + `partly-cloudy-${dn}.svg`;
  if (c === 3)                        return ICONS + 'overcast.svg';
  if (c === 45 || c === 48)           return ICONS + `fog-${dn}.svg`;
  if (c >= 51 && c <= 55)             return ICONS + `partly-cloudy-${dn}-drizzle.svg`;
  if (c === 56 || c === 57)           return ICONS + `partly-cloudy-${dn}-sleet.svg`;
  if (c === 61 || c === 63)           return ICONS + `partly-cloudy-${dn}-rain.svg`;
  if (c === 65)                       return ICONS + `overcast-${dn}-rain.svg`;
  if (c === 66 || c === 67)           return ICONS + `overcast-${dn}-sleet.svg`;
  if (c === 71 || c === 73)           return ICONS + `partly-cloudy-${dn}-snow.svg`;
  if (c === 75 || c === 77)           return ICONS + `overcast-${dn}-snow.svg`;
  if (c === 80 || c === 81)           return ICONS + `partly-cloudy-${dn}-rain.svg`;
  if (c === 82)                       return ICONS + `overcast-${dn}-rain.svg`;
  if (c === 85 || c === 86)           return ICONS + `overcast-${dn}-snow.svg`;
  if (c === 95)                       return ICONS + `thunderstorms-${dn}-rain.svg`;
  if (c === 96 || c === 99)           return ICONS + `thunderstorms-${dn}-hail.svg`;
  return ICONS + `partly-cloudy-${dn}.svg`;
}
const WX_DESC = {
  0:'Clear sky',1:'Mainly clear',2:'Partly cloudy',3:'Overcast',45:'Fog',48:'Rime fog',
  51:'Light drizzle',53:'Drizzle',55:'Dense drizzle',61:'Light rain',63:'Moderate rain',65:'Heavy rain',
  71:'Light snow',73:'Moderate snow',75:'Heavy snow',77:'Snow grains',80:'Light showers',
  81:'Moderate showers',82:'Heavy showers',85:'Light snow showers',86:'Heavy snow showers',
  95:'Thunderstorm',96:'Thunderstorm+hail',99:'Thunderstorm+heavy hail'
};

// Maps temperature values to bar position within the track (-10 to +40 scale)
function updateTempBar(cur, low, high) {
  // Use -10 to +40 scale (50° range) so bar fills more of track width realistically
  const MIN = -10, MAX = 40, RANGE = MAX - MIN;
  const clamp = v => Math.max(MIN, Math.min(MAX, v));
  cur = clamp(cur); low = clamp(low); high = clamp(high);
  const left  = ((low - MIN) / RANGE) * 100;
  const width = Math.max(22, ((high - low) / RANGE) * 100);
  const mark  = left + (((cur - low) / ((high - low) || 1)) * width);
  el('tempBar').style.left     = left + '%';
  el('tempBar').style.width    = Math.min(width, 100 - left) + '%';
  el('tempMarker').style.left  = Math.max(0, Math.min(98, mark)) + '%';
  el('lowTempDisplay').textContent  = Math.round(low)  + '° Low';
  el('highTempDisplay').textContent = Math.round(high) + '° High';
}

// Builds 5 forecast rows — each bar spans proportionally within the track
function renderForecast(daily) {
  const out = el('forecastContainer');
  out.innerHTML = '';
  const count = Math.min(5, (daily.time || []).length);
  for (let i = 0; i < count; i++) {
    const dt   = new Date(daily.time[i]);
    const minT = daily.temperature_2m_min[i];
    const maxT = daily.temperature_2m_max[i];
    const code = daily.weather_code?.[i] ?? daily.weathercode?.[i] ?? 2;
    const MIN_T = -10, MAX_T = 40, RANGE_T = MAX_T - MIN_T;
    const clampT = v => Math.max(MIN_T, Math.min(MAX_T, v));
    const lo = clampT(minT), hi = clampT(maxT);
    const left  = Math.max(0, ((lo - MIN_T) / RANGE_T) * 100);
    const width = Math.max(22, Math.min(100 - left, ((hi - lo) / RANGE_T) * 100));
    out.insertAdjacentHTML('beforeend', `
      <div class="flex items-center p-3 rounded-xl bg-white/5 hover:bg-white/10 transition duration-150">
        <div class="flex items-center w-2/12 sm:w-1/4">
          <div class="w-12 h-12 mr-3 flex-shrink-0"><img src="${iconFromCode(code)}" class="small-weather-icon"/></div>
          <div>
            <p class="font-semibold text-theme-primary text-lg">${dt.toLocaleDateString('en-US',{weekday:'short'})}</p>
            <p class="text-xs text-theme-subtle">${dt.getDate()}</p>
          </div>
        </div>
        <div class="flex items-center justify-between w-4/12 sm:w-1/4">
          <p class="text-base text-theme-subtle hidden sm:block">${WX_DESC[code] || 'Unknown'}</p>
          <p class="text-base text-theme-subtle">${Math.round(minT)}&deg;</p>
        </div>
        <div class="w-4/12 sm:w-2/4 mx-4 h-3 rounded-full bg-indigo-500/30 relative" style="overflow:visible">
          <div class="absolute h-full rounded-full temp-bar-gradient" style="left:${left}%;width:${width}%"></div>
        </div>
        <p class="font-bold text-xl text-theme-primary w-2/12 text-right">${Math.round(maxT)}&deg;</p>
      </div>`);
  }
}

// Main data fetch — pulls weather, triggers forecast, ML, and recommendations
async function fetchWeather() {
  const city = (el('cityInput').value || '').trim();
  if (!city) { showMsg('Please enter a city', 'error'); return; }

  el('locationName').textContent = 'Loading ' + city + '...';
  el('temperature').textContent  = '--°C';
  el('weatherDescription').textContent = 'Loading...';

  try {
    const payload = await (await fetch('/api/weather?city=' + encodeURIComponent(city))).json();
    const ow = payload.openWeather, omni = payload.openMeteoDaily;
    currentWeather = ow;
    currentPlace = {
      name: payload.geocoding?.name || city,
      country: payload.geocoding?.country || '',
      lat: payload.geocoding?.latitude,
      lon: payload.geocoding?.longitude
    };

    const wind = (ow.wind.speed * 3.6).toFixed(1);
    const prec = ow.rain?.['1h'] ?? ow.snow?.['1h'] ?? 0;

    el('locationName').textContent       = currentPlace.name + (currentPlace.country ? ', ' + currentPlace.country : '');
    el('temperature').textContent        = Math.round(ow.main.temp) + '°C';
    el('weatherDescription').textContent = ow.weather[0].description;
    el('windInfo').textContent           = 'Wind: ' + wind + ' km/h';
    el('pressureInfo').textContent       = 'Pressure: ' + ow.main.pressure + ' hPa';
    el('windSpeed').textContent          = wind + ' km/h';
    el('humidity').textContent           = ow.main.humidity + '%';
    el('precipitation').textContent      = prec + ' mm';
    el('weatherIcon').src                = iconFromDesc(ow.weather[0].description);

    const t = new Date(Date.now() + (ow.timezone ?? 0) * 1000);
    const D = ['Sunday','Monday','Tuesday','Wednesday','Thursday','Friday','Saturday'];
    const M = ['January','February','March','April','May','June','July','August','September','October','November','December'];
    el('currentDate').textContent = `${D[t.getUTCDay()]}, ${M[t.getUTCMonth()]} ${t.getUTCDate()}, ${t.getUTCFullYear()} | ${String(t.getUTCHours()).padStart(2,'0')}:${String(t.getUTCMinutes()).padStart(2,'0')}`;

    let maxT = Math.round(ow.main.temp + 4), minT = Math.round(ow.main.temp - 4);
    if (omni?.temperature_2m_max?.length) { maxT = Math.round(omni.temperature_2m_max[0]); minT = Math.round(omni.temperature_2m_min[0]); }
    el('tempRange').textContent = `High ${maxT}° | Low ${minT}°`;
    updateTempBar(ow.main.temp, minT, maxT);

    if (omni?.time) renderForecast(omni);
    else {
      const fb = { time: [], weather_code: [], temperature_2m_max: [], temperature_2m_min: [] };
      for (let i = 0; i < 5; i++) {
        const d = new Date(); d.setDate(d.getDate() + i);
        fb.time.push(d.toISOString().slice(0, 10));
        fb.weather_code.push(1);
        fb.temperature_2m_max.push(ow.main.temp + 3);
        fb.temperature_2m_min.push(ow.main.temp - 2);
      }
      renderForecast(fb);
    }

    positionSearch();
    await listUpcomingEvents();
    await loadRecommendations(ow, calendarEvents);
    await updateCommutePrediction(ow);
  } catch (err) {
    showMsg(err?.message || 'Failed to load weather', 'error');
    el('locationName').textContent       = 'City not found';
    el('temperature').textContent        = '--°C';
    el('weatherDescription').textContent = 'Unable to load data';
  }
}

function mapWeatherCode(id) {
  if (id >= 200 && id < 300) return 'thunderstorm';
  if (id >= 502 && id < 600) return 'heavy_rain';
  if (id >= 300 && id < 600) return 'rain';
  if (id >= 600 && id < 700) return 'snow';
  if (id >= 700 && id < 800) return 'fog';
  return 'clear';
}

// Calls Flask ML service; degrades gracefully if server is not running
async function updateCommutePrediction(ow) {
  el('risk-badge').textContent  = 'Analyzing...';
  el('risk-badge').className    = 'risk-badge';
  el('risk-confidence').textContent = '';
  el('risk-factors').innerHTML  = '';
  el('risk-recs').innerHTML     = '';
  try {
    const d = await (await post(ML_URL, {
      hour_of_day:        new Date().getHours(),
      temperature:        ow.main.temp,
      precipitation_rate: ow.rain?.['1h'] ?? ow.snow?.['1h'] ?? 0,
      visibility:         (ow.visibility / 1000) || 10,
      wind_speed:         ow.wind.speed * 3.6,
      weather_code:       mapWeatherCode(ow.weather[0].id),
      commute_mode:       el('commute-mode').value
    })).json();
    el('risk-badge').textContent      = d.risk_level;
    el('risk-badge').className        = 'risk-badge risk-' + (d.risk_level || '').toLowerCase();
    el('risk-confidence').textContent = ((d.confidence || 0) * 100).toFixed(1) + '% confidence';
    el('risk-factors').innerHTML = '<p class="font-semibold text-theme-primary mb-1">⚠️ Risk Factors</p>' + (d.risk_factors || []).map(f => `<div class="risk-item">${f}</div>`).join('');
    el('risk-recs').innerHTML    = '<p class="font-semibold text-theme-primary mb-1">💡 Recommendations</p>' + (d.recommendations || []).map(r => `<div class="rec-item">${r}</div>`).join('');
    el('prob-breakdown').innerHTML = Object.entries(d.probabilities || {}).map(([k, v]) => `<div class="prob-row"><span>${k}</span><span>${(v * 100).toFixed(1)}%</span></div>`).join('');
  } catch (e) {
    el('risk-badge').textContent      = 'Unavailable';
    el('risk-confidence').textContent = 'Flask server not running';
    el('risk-factors').innerHTML      = '<div class="risk-item">Start Flask server on port 5000 to enable ML predictions.</div>';
  }
}

function clearStaticRecs() {
  ['recommendationStatic1', 'recommendationStatic2', 'recommendationStatic3'].forEach(id => el(id)?.remove());
}
function renderRecs(recs) {
  clearStaticRecs();
  el('recommendationsList').innerHTML = (recs || []).map(r => {
    const typeColors = { critical:'#ef4444', warning:'#f59e0b', info:'#06b6d4', success:'#10b981' };
    const col = typeColors[r.type] || '#06b6d4';
    return `<div class="recommendation-card ${r.type || 'info'}">
      <span style="flex-shrink:0;min-width:58px;font-weight:700;font-size:.7rem;text-transform:uppercase;letter-spacing:.06em;color:${col};padding-top:.15rem">${r.type || 'info'}</span>
      <p style="margin:0;color:rgb(var(--text-secondary));font-size:.875rem;line-height:1.45">${r.message}</p>
    </div>`;
  }).join('');
}
function makeLocalRecs(ow, events) {
  const recs = [], temp = ow?.main?.temp, cond = (ow?.weather?.[0]?.main || '').toLowerCase();
  if (temp > 35) recs.push({ type: 'critical', message: `Extreme heat (${Math.round(temp)}°C) — avoid strenuous outdoor activity.` });
  if (cond.includes('rain')) recs.push({ type: 'warning', message: 'Rain expected — carry waterproof gear.' });
  if (events.length) recs.push({ type: 'info', message: `You have ${events.length} event(s) today — review weather impact on each.` });
  if (!recs.length) recs.push({ type: 'success', message: 'Conditions look favourable — no action needed.' });
  return recs.slice(0, 5);
}
// LLM recommendations via backend — falls back to local rules on failure
async function loadRecommendations(ow, events) {
  clearStaticRecs();
  el('recommendationsList').innerHTML = `<div class="recommendation-card info"><span class="spinner"></span><span style="font-size:.875rem">Generating AI recommendations...</span></div>`;
  try {
    const json = await (await post('/api/hf', { weatherData: ow, events, model: HF_MODEL })).json();
    renderRecs(Array.isArray(json) && json.length ? json : makeLocalRecs(ow, events));
  } catch (e) {
    renderRecs(makeLocalRecs(ow, events));
  }
}

// Called once Google API script loads — initialises the Calendar client
function gapiLoaded() {
  if (!window.gapi) return;
  gapi.load('client', async () => {
    try {
      await gapi.client.init({ apiKey: API_KEY, discoveryDocs: ['https://www.googleapis.com/discovery/v1/apis/calendar/v3/rest'] });
      gapiInited = true;
    } catch (e) { console.warn('gapi init failed', e); }
  });
}
// Sets up the OAuth2 token client after the GIS library loads
function gisLoaded() {
  if (!CLIENT_ID || !window.google?.accounts?.oauth2) return;
  tokenClient = google.accounts.oauth2.initTokenClient({
    client_id: CLIENT_ID,
    scope: SCOPES,
    callback: async resp => {
      if (resp.error) { showMsg('Calendar auth failed: ' + resp.error, 'error'); return; }
      await listUpcomingEvents();
      el('authorize_button').classList.add('hidden');
      el('signout_button').classList.remove('hidden');
      showMsg('Calendar connected!', 'info');
    }
  });
  gisInited = true;
}
function handleAuthClick() {
  if (!gapiInited) { showMsg('Google client not ready. Try again.', 'error'); return; }
  tokenClient.requestAccessToken({ prompt: 'consent' });
}
function handleSignoutClick() {
  try {
    const t = google?.accounts?.oauth2?.getToken()?.access_token;
    if (t) fetch('https://oauth2.googleapis.com/revoke?token=' + t, { method: 'POST' });
  } catch (e) {}
  el('authorize_button').classList.remove('hidden');
  el('signout_button').classList.add('hidden');
  el('calendarEventsContainer').innerHTML = calCard('Calendar Disconnected', 'Connect your calendar to see event impacts.');
  calendarEvents = [];
  showMsg('Calendar disconnected', 'info');
  if (currentWeather) loadRecommendations(currentWeather, []);
}
function calCard(title, msg) {
  return `<div class="p-3 rounded-xl border-l-4 event-impact-none bg-white/5"><p class="font-semibold text-theme-primary">${title}</p><p class="text-xs text-theme-secondary mt-1">${msg}</p></div>`;
}

async function getEventImpact(ev) {
  try {
    const startDt = ev.start?.dateTime ? new Date(ev.start.dateTime) : (ev.start?.date ? new Date(ev.start.date) : null);
    let lat = currentPlace.lat, lon = currentPlace.lon;
    if (ev.location) {
      try {
        const g = await (await fetch('https://geocoding-api.open-meteo.com/v1/search?name=' + encodeURIComponent(ev.location) + '&count=1')).json();
        if (g.results?.[0]) { lat = g.results[0].latitude; lon = g.results[0].longitude; }
      } catch (e) {}
    }
    const base  = (startDt || new Date()).getTime();
    const start = encodeURIComponent(new Date(base - 3 * 3600000).toISOString());
    const end   = encodeURIComponent(new Date(base + 3 * 3600000).toISOString());
    const hj    = await (await fetch(`https://api.open-meteo.com/v1/forecast?latitude=${lat}&longitude=${lon}&hourly=temperature_2m,precipitation,weathercode,windspeed_10m&start=${start}&end=${end}&timezone=auto`)).json();
    const times = hj.hourly?.time || [];
    let idx = 0;
    if (startDt && times.length) {
      let best = Infinity;
      times.forEach((t, i) => { const d = Math.abs(new Date(t) - startDt); if (d < best) { best = d; idx = i; } });
    }
    const temp = hj.hourly.temperature_2m?.[idx] ?? null;
    const prec = hj.hourly.precipitation?.[idx] ?? 0;
    const code = hj.hourly.weathercode?.[idx] ?? 0;
    const wind = hj.hourly.windspeed_10m?.[idx] ?? 0;
    let cls = 'event-impact-optimal', badge = 'bg-green-600/70', label = 'Optimal', text = 'Weather looks favourable.';
    if ([95,96,99].includes(code) || prec >= 8 || wind >= 25 || (temp !== null && (temp <= -5 || temp >= 38))) {
      cls = 'event-impact-severe'; badge = 'bg-red-600/70'; label = 'Severe'; text = 'Severe weather — consider rescheduling.';
    } else if (prec >= 2 || wind >= 15 || (temp !== null && (temp <= 0 || temp >= 32))) {
      cls = 'event-impact-moderate'; badge = 'bg-yellow-600/70'; label = 'Moderate'; text = 'Weather may affect this event — review plans.';
    }
    return { cls, badge, label, text, detail: `${startDt ? startDt.toLocaleString() : 'event time'} — Temp:${temp !== null ? Math.round(temp) + '°C' : 'N/A'}, Precip:${prec}mm, Wind:${wind}km/h, ${WX_DESC[code] || 'Unknown'}` };
  } catch (e) {
    return { cls: 'event-impact-none', badge: 'bg-gray-600/70', label: 'Unknown', text: 'Unable to assess impact.', detail: 'Could not fetch forecast.' };
  }
}

// Fetches next 12 events then runs impact assessment for each in parallel
async function listUpcomingEvents() {
  if (!gapiInited) return;
  try {
    const res = await gapi.client.calendar.events.list({ calendarId: 'primary', timeMin: new Date().toISOString(), showDeleted: false, singleEvents: true, maxResults: 12, orderBy: 'startTime' });
    const evts = res.result.items || [];
    const container = el('calendarEventsContainer');
    if (!evts.length) {
      container.innerHTML = calCard('No upcoming events', 'You have no events on your primary calendar.');
      calendarEvents = [];
      if (currentWeather) loadRecommendations(currentWeather, []);
      return;
    }
    const impacts = await Promise.all(evts.map(ev => getEventImpact(ev)));
    container.innerHTML = '';
    evts.forEach((ev, i) => {
      const imp  = impacts[i];
      const start = ev.start?.dateTime || ev.start?.date;
      const time  = start ? new Date(start).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : 'All day';
      const detId = 'ev-' + i;
      const div   = document.createElement('div');
      div.className = `p-3 rounded-xl border-l-4 ${imp.cls} bg-white/5 mb-2`;
      div.innerHTML = `
        <div class="flex justify-between items-center">
          <span class="font-semibold text-theme-primary">${ev.summary || '(No title)'}</span>
          <div style="display:flex;gap:.4rem;align-items:center">
            <span class="text-xs font-medium px-2 py-0.5 rounded-full text-white ${imp.badge}">${imp.label}</span>
            <button class="text-xs px-2 py-0.5 rounded-full glass-card" onclick="document.getElementById('${detId}').classList.toggle('hidden')">Details</button>
          </div>
        </div>
        <p class="text-xs text-theme-secondary mt-1">${time}${ev.location ? ' • ' + ev.location : ''}</p>
        <p class="text-sm text-theme-subtle mt-1">${imp.text}</p>
        <div id="${detId}" class="hidden mt-2 p-2 rounded bg-white/5 text-xs text-theme-secondary">${imp.detail}</div>`;
      container.appendChild(div);
    });
    calendarEvents = evts;
    if (currentWeather) loadRecommendations(currentWeather, calendarEvents);
  } catch (e) {
    showMsg('Failed to load calendar events', 'error');
  }
}

// Chatbot wiring — sends message + weather/calendar context to /api/chat
function initChatbot() {
  const win   = el('chatbot-window');
  const input = el('chat-input');
  const btn   = el('send-button');
  const msgs  = el('chat-messages');

  el('chatbot-icon')?.addEventListener('click', () => { win.style.display = 'flex'; input.focus(); });
  el('close-chat')?.addEventListener('click',  () => { win.style.display = 'none'; });

  function addMsg(who, text) {
    const d = document.createElement('div');
    d.className   = 'message ' + who;
    d.textContent = text;
    msgs.appendChild(d);
    msgs.scrollTop = msgs.scrollHeight;
    return d;
  }

  // Snapshot of current weather panel values sent as AI context
  function buildWeatherContext() {
    const loc  = el('locationName')?.textContent || 'Unknown location';
    const temp = el('temperature')?.textContent  || '';
    const desc = el('weatherDescription')?.textContent || '';
    const wind = el('windInfo')?.textContent     || '';
    const hum  = el('humidity')?.textContent     || '';
    const prec = el('precipitation')?.textContent || '';
    const risk = el('risk-badge')?.textContent   || '';
    const mode = el('commute-mode')?.value || '';
    return `Location: ${loc}. Temperature: ${temp}. Conditions: ${desc}. ${wind}. Humidity: ${hum}. Precipitation: ${prec}. Commute mode: ${mode}, risk level: ${risk}.`;
  }

  // Formats calendar events into plain text for the AI system prompt
  function buildEventsContext() {
    if (!calendarEvents.length) return '';
    return calendarEvents.slice(0, 5).map(ev => {
      const start = ev.start?.dateTime || ev.start?.date;
      const time  = start ? new Date(start).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : 'All day';
      return `- "${ev.summary || 'Untitled'}" at ${time}${ev.location ? ' (' + ev.location + ')' : ''}`;
    }).join('\n');
  }

  async function send() {
    const msg = (input.value || '').trim();
    if (!msg) return;

    addMsg('user', msg);
    input.value  = '';
    btn.disabled = true;

    // Typing indicator
    const typingDiv = document.createElement('div');
    typingDiv.className = 'message bot typing-indicator';
    typingDiv.innerHTML = '<span></span><span></span><span></span>';
    msgs.appendChild(typingDiv);
    msgs.scrollTop = msgs.scrollHeight;

    try {
      const res = await post('/api/chat', {
        message: msg,
        history: chatHistory.slice(-6),
        weatherContext: buildWeatherContext(),
        eventsContext: buildEventsContext()
      });
      const data  = await res.json();
      const reply = data.reply || 'Sorry, no response.';

      typingDiv.remove();
      addMsg('bot', reply);

      chatHistory.push({ role: 'user', content: msg });
      chatHistory.push({ role: 'assistant', content: reply });
      if (chatHistory.length > 20) chatHistory = chatHistory.slice(-20);

      post('/save-chat', { user: msg, bot: reply, timestamp: new Date().toISOString(), location: el('locationName')?.textContent }).catch(() => {});
    } catch (e) {
      typingDiv.remove();
      addMsg('bot', 'Sorry, something went wrong. Please try again.');
    }

    btn.disabled = !input.value.trim();
  }

  btn?.addEventListener('click', send);
  input?.addEventListener('keypress', e => { if (e.key === 'Enter') send(); });
  input?.addEventListener('input', () => { btn.disabled = !input.value.trim(); });
  if (btn) btn.disabled = true;
}

window.onload = function () {
  if (window.lucide?.createIcons) lucide.createIcons();
  initTheme();

  const now = new Date();
  el('currentDate').textContent = now.toLocaleDateString('en-US', { weekday: 'long', year: 'numeric', month: 'long', day: 'numeric' }) + ' | ' + now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

  el('theme-toggle')?.addEventListener('click', toggleTheme);
  el('searchButton')?.addEventListener('click', fetchWeather);
  el('cityInput')?.addEventListener('keydown', e => { if (e.key === 'Enter') fetchWeather(); });
  el('authorize_button')?.addEventListener('click', handleAuthClick);
  el('signout_button')?.addEventListener('click', handleSignoutClick);
  el('refresh_button')?.addEventListener('click', () => { showMsg('Refreshing...', 'info'); listUpcomingEvents(); });
  el('commute-mode')?.addEventListener('change', () => { if (currentWeather) updateCommutePrediction(currentWeather); });
  el('show-details')?.addEventListener('click', function () {
    const d = el('prob-details');
    const show = d.style.display !== 'block';
    d.style.display = show ? 'block' : 'none';
    this.textContent = show ? '📊 Hide Details' : '📊 Show Detailed Analysis';
  });

  try { if (typeof gapi !== 'undefined') gapiLoaded(); } catch (e) {}
  try { if (typeof google !== 'undefined' && google.accounts?.oauth2) gisLoaded(); } catch (e) {}
  const poll = setInterval(() => {
    if (!gapiInited && typeof gapi !== 'undefined') try { gapiLoaded(); } catch (e) {}
    if (!gisInited && typeof google !== 'undefined' && google.accounts?.oauth2) try { gisLoaded(); } catch (e) {}
    if (gapiInited && gisInited) clearInterval(poll);
  }, 800);

  initChatbot();
  window.addEventListener('resize', positionSearch);
  window.addEventListener('scroll', positionSearch);
  setTimeout(() => fetchWeather().then(positionSearch), 300);
};
