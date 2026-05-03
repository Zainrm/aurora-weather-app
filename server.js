// Load .env first — API keys must be set before anything else runs
require('dotenv').config();
const express = require('express');
const fetch = global.fetch || require('node-fetch');
const { createClient } = require('@supabase/supabase-js');

const app = express();
app.use(express.json());
app.use(express.static('public'));

const PORT = process.env.PORT || 3000;
const OPENWEATHER_APPID = process.env.OPENWEATHER_APPID;
const HF_TOKEN = process.env.HF_TOKEN;
const HF_MODEL = process.env.HF_MODEL || 'openai/gpt-oss-120b:fireworks-ai';

// Supabase client for chat history persistence
const supabase = createClient(
  process.env.SUPABASE_URL,
  process.env.SUPABASE_ANON_KEY
);

// HuggingFace sometimes wraps JSON in markdown — this strips it out
function tryParseAssistantContent(content) {
  if (!content) return null;
  const arrMatch = content.match(/\[\s*{[\s\S]*}\s*\]/);
  if (arrMatch) {
    try { return JSON.parse(arrMatch[0]); } catch (e) {}
  }
  try {
    const direct = JSON.parse(content);
    if (Array.isArray(direct)) return direct;
  } catch (e) {}
  return null;
}

// Weather route: geocode city → fetch OWM current + Open-Meteo forecast in parallel
app.get('/api/weather', async (req, res) => {
  try {
    const city = (req.query.city || '').trim();
    if (!city) return res.status(400).send('city query required');

    const geoResp = await fetch(`https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(city)}&count=1`);
    if (!geoResp.ok) return res.status(502).send('geocoding failed');
    const geo = await geoResp.json();
    if (!geo.results?.[0]) return res.status(404).send('City not found');
    const { latitude, longitude, name, country } = geo.results[0];

    if (!OPENWEATHER_APPID) return res.status(500).send('OpenWeather API key not configured');

    const owResp = await fetch(`https://api.openweathermap.org/data/2.5/weather?lat=${latitude}&lon=${longitude}&appid=${OPENWEATHER_APPID}&units=metric`);
    const owJson = await owResp.json();

    const omniResp = await fetch(`https://api.open-meteo.com/v1/forecast?latitude=${latitude}&longitude=${longitude}&daily=weathercode,temperature_2m_max,temperature_2m_min&timezone=auto`);
    const omniJson = omniResp.ok ? await omniResp.json() : null;

    return res.json({
      geocoding: { name, country, latitude, longitude },
      openWeather: owJson,
      openMeteoDaily: omniJson?.daily || omniJson
    });
  } catch (err) {
    console.error('weather error', err);
    res.status(500).send('weather proxy error');
  }
});

// Recommendations route: builds prompt from weather + events, calls HuggingFace
app.post('/api/hf', async (req, res) => {
  try {
    if (!HF_TOKEN) return res.status(500).send('HF token not configured');

    const { weatherData, events, model } = req.body || {};
    const modelId = model || HF_MODEL;

    const eventsContext = (events || []).map(ev => {
      const startTime = ev.start?.dateTime
        ? new Date(ev.start.dateTime).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
        : 'All day';
      return `- "${ev.summary}" at ${startTime}${ev.location ? ` (${ev.location})` : ''}`;
    }).join('\n');

    const prompt = `Analyze these weather conditions and provide actionable recommendations.

WEATHER: ${weatherData?.name || 'Unknown'} — ${weatherData?.main ? Math.round(weatherData.main.temp) + '°C' : 'N/A'}, ${weatherData?.weather?.[0]?.description || 'N/A'}, wind ${weatherData?.wind ? (weatherData.wind.speed * 3.6).toFixed(1) + ' km/h' : 'N/A'}, humidity ${weatherData?.main?.humidity ?? 'N/A'}%

EVENTS TODAY:
${eventsContext || 'None'}

Return ONLY a valid JSON array of 2-3 objects: [{"type":"critical|warning|info|success","message":"one sentence advice"}]`;

    const hfRes = await fetch('https://router.huggingface.co/v1/chat/completions', {
      method: 'POST',
      headers: { 'Authorization': `Bearer ${HF_TOKEN}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: modelId, messages: [{ role: 'user', content: prompt }], max_tokens: 400, temperature: 0.5 })
    });

    if (!hfRes.ok) return res.json(fallbackRecs(weatherData, events));

    const hfJson = await hfRes.json();
    const content = hfJson.choices?.[0]?.message?.content ?? '';
    const parsed = tryParseAssistantContent(content);
    if (parsed?.length) return res.json(parsed);
    return res.json(fallbackRecs(weatherData, events));
  } catch (err) {
    console.error('hf error', err);
    return res.json(fallbackRecs(req.body?.weatherData, req.body?.events));
  }
});

// AI chatbot endpoint — sends conversation history to HF
// Chatbot route: sends full conversation history and weather/calendar context to LLM
app.post('/api/chat', async (req, res) => {
  try {
    if (!HF_TOKEN) return res.json({ reply: 'AI not configured.' });

    const { message, history, weatherContext, eventsContext } = req.body || {};

    const systemPrompt = `You are Aurora, an intelligent weather assistant. Give helpful, complete answers in 2-4 sentences. Never cut off mid-sentence.
Current weather: ${weatherContext || 'No weather data yet.'}
${eventsContext ? 'Calendar events today:\n' + eventsContext : 'No calendar events loaded.'}
Answer questions about weather, forecasts, commute safety, and events. Be specific and practical.`;

    const messages = [
      { role: 'system', content: systemPrompt },
      ...(history || []).slice(-6),
      { role: 'user', content: message }
    ];

    const hfRes = await fetch('https://router.huggingface.co/v1/chat/completions', {
      method: 'POST',
      headers: { 'Authorization': `Bearer ${HF_TOKEN}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: HF_MODEL, messages, max_tokens: 350, temperature: 0.65 })
    });

    if (!hfRes.ok) return res.json({ reply: 'Sorry, I could not get a response right now.' });

    const data = await hfRes.json();
    let reply = data.choices?.[0]?.message?.content?.trim() || 'Sorry, no response.';
    // Ensure reply ends at a sentence boundary if it seems cut off
    if (reply && !reply.match(/[.!?]$/)) {
      const lastPunct = Math.max(reply.lastIndexOf('.'), reply.lastIndexOf('!'), reply.lastIndexOf('?'));
      if (lastPunct > reply.length * 0.5) reply = reply.slice(0, lastPunct + 1);
    }
    return res.json({ reply });
  } catch (err) {
    console.error('chat error', err);
    return res.json({ reply: 'Something went wrong. Please try again.' });
  }
});

// Used when HuggingFace is unavailable — generates basic rules-based cards
function fallbackRecs(weatherData, events) {
  const recs = [];
  const temp = weatherData?.main?.temp ?? null;
  const cond = (weatherData?.weather?.[0]?.main || '').toLowerCase();
  if (temp !== null && temp > 35) recs.push({ type: 'critical', message: `Extreme heat (${Math.round(temp)}°C) — avoid strenuous outdoor activity and stay hydrated.` });
  if (cond.includes('rain')) recs.push({ type: 'warning', message: 'Rain expected — carry waterproof gear and allow extra travel time.' });
  if ((events || []).length) recs.push({ type: 'info', message: `You have ${events.length} event(s) today — check each for weather impact.` });
  if (!recs.length) recs.push({ type: 'success', message: 'Conditions look favourable — no special action required.' });
  return recs.slice(0, 3);
}

// Persists each chatbot exchange to Supabase chat_history table
app.post('/save-chat', async (req, res) => {
  try {
    const { user, bot, timestamp, location } = req.body || {};
    if (!user || !bot) return res.status(400).json({ status: 'error', message: 'Missing fields' });

    const { error } = await supabase.from('chat_history').insert({
      user_message: user,
      bot_reply: bot,
      location: location || null,
      created_at: timestamp || new Date().toISOString()
    });

    if (error) {
      console.error('Supabase insert error:', error.message);
      return res.status(500).json({ status: 'error', message: error.message });
    }
    return res.json({ status: 'saved' });
  } catch (err) {
    console.error('save-chat error', err);
    res.status(500).json({ status: 'error' });
  }
});

app.listen(PORT, () => console.log(`Server running on port ${PORT}`));
