#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
using namespace juce;

struct P { const char* id; const char* name; float lo, hi, def; };
static const P params[] = {
 {"tune","Autotune %",0,100,80}, {"speed","Retune ms",0,200,60},
 {"hpf","Pasa altos Hz",20,250,90}, {"b1","120 Hz",-12,12,0}, {"b2","Barro 250",-12,12,-2},
 {"b3","Caja 500",-12,12,-1}, {"b4","1 kHz",-12,12,0}, {"b5","Presencia 3k",-12,12,2},
 {"b6","Claridad 5k",-12,12,1}, {"b7","Brillo 10k",-12,12,3},
 {"thr","Comp umbral",-48,0,-18}, {"ratio","Comp ratio",1,10,3}, {"gain","Ganancia dB",-12,18,3},
 {"ds","De-Esser %",0,100,40}, {"sat","Saturación %",0,100,10}, {"cho","Chorus %",0,100,0},
 {"dbl","Doubler %",0,100,0}, {"dms","Delay ms",50,900,350}, {"fb","Feedback %",0,80,25},
 {"dmix","Delay mix %",0,100,12}, {"size","Reverb tamaño",0,100,60}, {"rmix","Reverb mix %",0,100,18}
};
static const StringArray keys {"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"};
static const StringArray scales {"Mayor","Menor","Cromática"};
static const StringArray verbs {"Hall","Plate"};

// Presets: 8 categorías, cada una con un valor base y variaciones
struct Cat { const char* name; int count; float tune, speed, bright, comp, sat, dbl, dmix, rmix, size; };
static const Cat cats[] = {
 {"Romántica",60,70,90,2,-18,8,0,12,24,75}, {"Moderna",50,85,40,4,-22,12,10,14,16,55},
 {"Sensual",40,75,80,2,-20,18,8,20,26,70}, {"Urbana",40,100,5,4,-26,25,15,18,12,45},
 {"Masculina",40,75,60,2,-20,14,0,10,15,55}, {"Femenina",20,75,60,3,-19,7,0,12,20,60},
 {"Coros",30,90,30,2,-24,8,60,15,30,70}, {"Efectos",20,100,0,5,-28,45,50,45,45,90} };

struct Proc : AudioProcessor {
 AudioProcessorValueTreeState state;
 int program = 0;
 double sr = 44100;
 // autotune
 std::array<float,8192> ring[2] {};
 int w = 0, hop = 0; float phase = 0, ratio = 1, target = 1;
 dsp::ProcessorDuplicator<dsp::IIR::Filter<float>, dsp::IIR::Coefficients<float>> eq[8];
 dsp::Compressor<float> comp;
 dsp::LinkwitzRileyFilter<float> split;
 float env = 0;
 dsp::Chorus<float> chorus, doubler;
 dsp::DelayLine<float> delay { 192000 };
 dsp::Reverb reverb;

 static AudioProcessorValueTreeState::ParameterLayout layout() {
  AudioProcessorValueTreeState::ParameterLayout l;
  for (auto& p : params) l.add(std::make_unique<AudioParameterFloat>(ParameterID{p.id,1}, p.name, NormalisableRange<float>(p.lo,p.hi,0.1f), p.def));
  l.add(std::make_unique<AudioParameterChoice>(ParameterID{"key",1},"Tono",keys,0));
  l.add(std::make_unique<AudioParameterChoice>(ParameterID{"scale",1},"Escala",scales,0));
  l.add(std::make_unique<AudioParameterChoice>(ParameterID{"verb",1},"Reverb tipo",verbs,0));
  return l;
 }
 Proc() : AudioProcessor(BusesProperties().withInput("In",AudioChannelSet::stereo()).withOutput("Out",AudioChannelSet::stereo())),
          state(*this,nullptr,"S",layout()) {}
 float v(const char* id) const { return state.getRawParameterValue(id)->load(); }
 bool isBusesLayoutSupported(const BusesLayout& b) const override {
  return b.getMainInputChannelSet()==AudioChannelSet::stereo() && b.getMainOutputChannelSet()==AudioChannelSet::stereo(); }

 void prepareToPlay(double rate, int block) override {
  sr = rate; dsp::ProcessSpec s { rate, (uint32) block, 2 };
  for (auto& f : eq) f.prepare(s);
  comp.prepare(s); split.prepare(s); split.setCutoffFrequency(5500);
  chorus.prepare(s); doubler.prepare(s); delay.prepare(s); reverb.prepare(s);
  ring[0].fill(0); ring[1].fill(0);
 }
 void releaseResources() override {}

 void detect() {
  const int N = 2048, lo = (int)(sr/800), hi = jmin((int)(sr/80), 2400);
  auto at = [&](int i) { return ring[0][(size_t)((w - 1 - i) & 8191)]; };
  float best = 0; int lag = 0; float prev = 0; bool rising = false;
  for (int L = lo; L < hi; ++L) {
   float xy = 0, xx = 1e-9f, yy = 1e-9f;
   for (int i = 0; i < N; i += 2) { float a = at(i), b = at(i+L); xy += a*b; xx += a*a; yy += b*b; }
   float c = xy / std::sqrt(xx*yy);
   if (c > prev) rising = true; else if (rising && prev > best + 0.03f && prev > 0.8f) { best = prev; lag = L-1; rising = false; }
   prev = c;
  }
  target = 1;
  if (lag == 0) return;
  float note = 69 + 12*std::log2((float)(sr/lag)/440.0f);
  int sc = (int)v("scale"), key = (int)v("key"); float nearest = note, dist = 99;
  for (int n = (int)note - 2; n <= (int)note + 3; ++n) {
   int d = (n - key + 120) % 12;
   bool ok = sc == 2 || (sc == 0 ? (0xAB5 >> d) & 1 : (0x5AD >> d) & 1);
   if (ok && std::abs(n-note) < dist) { dist = std::abs(n-note); nearest = (float)n; }
  }
  target = std::pow(2.0f, (nearest-note)*v("tune")*0.01f/12.0f);
 }

 void processBlock(AudioBuffer<float>& buf, MidiBuffer&) override {
  ScopedNoDenormals nd;
  const int n = buf.getNumSamples();
  auto* L = buf.getWritePointer(0); auto* R = buf.getWritePointer(1);
  const float win = (float)sr*0.03f, amt = v("tune");
  const float k = 1.0f - std::exp(-1.0f / (float)(sr*(v("speed")+1)*0.001));
  for (int i = 0; i < n; ++i) {
   ring[0][(size_t)w] = L[i]; ring[1][(size_t)w] = R[i]; w = (w+1) & 8191;
   if (++hop >= 512) { hop = 0; detect(); }
   ratio += k*(target-ratio);
   phase += (1.0f-ratio)/win; phase -= std::floor(phase);
   if (amt <= 0) continue;
   float out[2] {0,0};
   for (int t = 0; t < 2; ++t) {
    float ph = phase + 0.5f*t; ph -= std::floor(ph);
    float g = std::sin(MathConstants<float>::pi*ph); g *= g;
    float pos = (float)(w-1) - ph*win - 2 + 8192; int a = (int)pos; float fr = pos - a;
    for (int c = 0; c < 2; ++c) out[c] += g*(ring[c][(size_t)(a&8191)]*(1-fr) + ring[c][(size_t)((a+1)&8191)]*fr);
   }
   L[i] = out[0]; R[i] = out[1];
  }
  dsp::AudioBlock<float> block(buf); dsp::ProcessContextReplacing<float> ctx(block);
  using C = dsp::IIR::ArrayCoefficients<float>;
  auto db = [&](const char* id) { return Decibels::decibelsToGain(v(id)); };
  *eq[0].state = C::makeHighPass(sr, v("hpf"));
  *eq[1].state = C::makeLowShelf(sr, 120, 0.7f, db("b1"));
  const float fq[] {250,500,1000,3000,5000}; const char* ids[] {"b2","b3","b4","b5","b6"};
  for (int i = 0; i < 5; ++i) *eq[i+2].state = C::makePeakFilter(sr, fq[i], 1.0f, db(ids[i]));
  *eq[7].state = C::makeHighShelf(sr, 10000, 0.7f, db("b7"));
  for (auto& f : eq) f.process(ctx);

  const float ds = v("ds")*0.01f;
  for (int i = 0; i < n; ++i) {
   float lo[2], hi[2];
   split.processSample(0, L[i], lo[0], hi[0]); split.processSample(1, R[i], lo[1], hi[1]);
   float peak = jmax(std::abs(hi[0]), std::abs(hi[1]));
   env = jmax(peak, env*0.995f);
   float g = env > 0.06f ? 1 - ds*(1 - 0.06f/env) : 1;
   L[i] = lo[0] + hi[0]*g; R[i] = lo[1] + hi[1]*g;
  }
  comp.setThreshold(v("thr")); comp.setRatio(v("ratio")); comp.setAttack(8); comp.setRelease(120);
  comp.process(ctx);

  const float drive = 1 + v("sat")*0.04f, out = db("gain");
  for (int i = 0; i < n; ++i) { L[i] = std::tanh(L[i]*drive)/drive*out; R[i] = std::tanh(R[i]*drive)/drive*out; }

  chorus.setRate(0.8f); chorus.setDepth(0.25f); chorus.setCentreDelay(8); chorus.setFeedback(0); chorus.setMix(v("cho")*0.005f);
  chorus.process(ctx);
  doubler.setRate(0.2f); doubler.setDepth(0.08f); doubler.setCentreDelay(24); doubler.setFeedback(0); doubler.setMix(v("dbl")*0.005f);
  doubler.process(ctx);

  delay.setDelay(jmin(v("dms")*(float)sr*0.001f, 191000.0f));
  const float fb = v("fb")*0.01f, dm = v("dmix")*0.01f;
  for (int i = 0; i < n; ++i) {
   float a = delay.popSample(0), b = delay.popSample(1);
   delay.pushSample(0, (L[i]+R[i])*0.5f + b*fb); delay.pushSample(1, a*fb); // ping-pong
   L[i] += a*dm; R[i] += b*dm;
  }
  const bool plate = v("verb") > 0.5f; const float mix = v("rmix")*0.01f;
  dsp::Reverb::Parameters rp;
  rp.roomSize = v("size")*0.01f*(plate ? 0.7f : 1.0f); rp.damping = plate ? 0.15f : 0.55f;
  rp.width = 1; rp.wetLevel = mix*0.5f; rp.dryLevel = 1 - mix*0.5f;
  reverb.setParameters(rp); reverb.process(ctx);
 }

 void set(const char* id, float val) { auto* p = state.getParameter(id); p->setValueNotifyingHost(p->convertTo0to1(val)); }
 static std::pair<int,int> locate(int i) { int c = 0; while (i >= cats[c].count) i -= cats[c++].count; return {c,i}; }
 int getNumPrograms() override { return 300; }
 int getCurrentProgram() override { return program; }
 const String getProgramName(int i) override { auto [c,n] = locate(i); return String::fromUTF8(cats[c].name) + " " + String(n+1); }
 void changeProgramName(int, const String&) override {}
 void setCurrentProgram(int i) override {
  program = jlimit(0,299,i); auto [c,n] = locate(program); auto& b = cats[c];
  const int a = n%5, s = (n/5)%4, r = n/20;
  for (auto& p : params) set(p.id, p.def);
  set("tune", b.tune); set("speed", b.speed + a*6); set("b7", b.bright + s - 1); set("b5", 1.0f + r);
  set("thr", b.comp - a); set("sat", b.sat + s*3); set("dbl", b.dbl); set("dmix", b.dmix + a*2 - 2);
  set("rmix", b.rmix + s*3 - 3); set("size", b.size + a*3 - 6); set("dms", 280.0f + 60*s); set("verb", (float)(n%2));
  if (c == 4) set("hpf", 75); if (c == 5) set("hpf", 120);
 }

 struct Editor : AudioProcessorEditor {
  LookAndFeel_V4 laf; ComboBox presets; OwnedArray<Slider> knobs; OwnedArray<Label> names;
  OwnedArray<AudioProcessorValueTreeState::SliderAttachment> links;
  Editor(Proc& p) : AudioProcessorEditor(p) {
   const Colour gold(0xffd4af37);
   laf.setColour(Slider::rotarySliderFillColourId, gold); laf.setColour(Slider::thumbColourId, gold);
   laf.setColour(Slider::textBoxOutlineColourId, Colours::transparentBlack);
   setLookAndFeel(&laf);
   for (int i = 0; i < 300; ++i) presets.addItem(p.getProgramName(i), i+1);
   presets.setSelectedId(p.program+1, dontSendNotification);
   presets.onChange = [this,&p] { p.setCurrentProgram(presets.getSelectedId()-1); };
   addAndMakeVisible(presets);
   StringArray ids, titles;
   for (auto& q : params) { ids.add(q.id); titles.add(String::fromUTF8(q.name)); }
   ids.addArray({"key","scale","verb"}); titles.addArray({"Tono","Escala","Reverb tipo"});
   for (int i = 0; i < ids.size(); ++i) {
    auto* s = knobs.add(new Slider(Slider::RotaryHorizontalVerticalDrag, Slider::TextBoxBelow));
    auto* l = names.add(new Label({}, titles[i])); l->setJustificationType(Justification::centred);
    addAndMakeVisible(s); addAndMakeVisible(l);
    links.add(new AudioProcessorValueTreeState::SliderAttachment(p.state, ids[i], *s));
   }
   setSize(900, 600);
  }
  ~Editor() override { setLookAndFeel(nullptr); }
  void paint(Graphics& g) override {
   g.fillAll(Colour(0xff101010)); g.setColour(Colour(0xffd4af37)); g.setFont(28.0f);
   g.drawText("BACHATA VOCAL PRO", 20, 10, 400, 40, Justification::centredLeft);
  }
  void resized() override {
   presets.setBounds(600, 15, 280, 30);
   for (int i = 0; i < knobs.size(); ++i) {
    int x = 10 + (i%7)*126, y = 65 + (i/7)*132;
    names[i]->setBounds(x, y, 120, 20); knobs[i]->setBounds(x, y+20, 120, 105);
   }
  }
 };
 AudioProcessorEditor* createEditor() override { return new Editor(*this); }
 bool hasEditor() const override { return true; }
 const String getName() const override { return "Bachata Vocal Pro"; }
 bool acceptsMidi() const override { return false; }
 bool producesMidi() const override { return false; }
 double getTailLengthSeconds() const override { return 5; }
 void getStateInformation(MemoryBlock& m) override {
  auto t = state.copyState(); t.setProperty("program", program, nullptr);
  if (auto x = t.createXml()) copyXmlToBinary(*x, m); }
 void setStateInformation(const void* d, int size) override {
  if (auto x = getXmlFromBinary(d, size)) { auto t = ValueTree::fromXml(*x); program = t.getProperty("program", 0); state.replaceState(t); } }
};
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Proc(); }
