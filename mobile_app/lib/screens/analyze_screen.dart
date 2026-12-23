import 'package:flutter/material.dart';
import '../services/history_service.dart';
import '../services/sentiment_engine.dart';
import '../theme.dart';
import '../widgets/pulse_chart.dart';

class AnalyzeScreen extends StatefulWidget {
  final SentimentEngine engine;
  final HistoryService history;

  const AnalyzeScreen({
    super.key,
    required this.engine,
    required this.history,
  });

  @override
  State<AnalyzeScreen> createState() => _AnalyzeScreenState();
}

class _AnalyzeScreenState extends State<AnalyzeScreen> {
  final TextEditingController _ctrl = TextEditingController();
  SentimentAnalysis? _result;
  bool _busy = false;
  String? _error;

  static const _samples = [
    'İlk başta sıkıcı sandım ama oyunculuk ve sonu harika çıktı kesinlikle izleyin',
    'IŞIK ve sinematografi çok iyi fakat senaryo hiç fena değil diyemem 👎',
    'Harika film 🤮',
    'Not bad at all, the second half was actually brilliant!',
    'Total waste of time, great trailer but awful plot 😴',
    'Film 124 dakika sürüyor.',
  ];

  void _runAnalysis() {
    final txt = _ctrl.text.trim();
    if (txt.isEmpty) {
      setState(() {
        _error = 'Analiz için bir film yorumu yazın veya yukarıdaki örneklerden seçin.';
        _result = null;
      });
      return;
    }
    setState(() {
      _busy = true;
      _error = null;
    });
    Future.microtask(() async {
      try {
        final res = widget.engine.analyze(txt);
        await widget.history.add(HistoryEntry(
          text: txt,
          lang: res.lang,
          label: res.label,
          posProb: res.posProb,
          timestampIso: DateTime.now().toIso8601String(),
        ));
        if (!mounted) return;
        setState(() {
          _result = res;
          _busy = false;
        });
      } catch (e) {
        if (!mounted) return;
        setState(() {
          _error = 'Tahmin sırasında hata oluştu: $e';
          _busy = false;
        });
      }
    });
  }

  Color _labelColor(String label) {
    if (label == 'Olumlu') return FilmNabziPalette.tealBright;
    if (label == 'Olumsuz') return FilmNabziPalette.coral;
    return FilmNabziPalette.amber;
  }

  String _langText(String code) {
    switch (code) {
      case 'tr':
        return 'Türkçe';
      case 'en':
        return 'İngilizce';
      case 'mixed':
        return 'Karışık (TR+EN)';
      default:
        return 'Belirsiz';
    }
  }

  @override
  Widget build(BuildContext context) {
    final res = _result;
    return ListView(
      padding: const EdgeInsets.fromLTRB(18, 12, 18, 28),
      children: [
        Card(
          child: Padding(
            padding: const EdgeInsets.all(15),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    const Icon(Icons.offline_bolt_rounded, color: FilmNabziPalette.tealBright, size: 18),
                    const SizedBox(width: 6),
                    Text('İnternetsiz analiz hazır', style: TextStyle(fontSize: 12, fontWeight: FontWeight.w600, color: FilmNabziPalette.tealBright)),
                  ],
                ),
                const SizedBox(height: 10),
                TextField(
                  controller: _ctrl,
                  minLines: 3,
                  maxLines: 6,
                  decoration: const InputDecoration(
                    hintText: 'Türkçe veya İngilizce film yorumunu buraya yazın...',
                  ),
                ),
                const SizedBox(height: 10),
                Wrap(
                  spacing: 6,
                  runSpacing: 6,
                  children: _samples
                      .map((s) => ActionChip(
                            label: Text(s.length > 26 ? '${s.substring(0, 26)}…' : s, style: const TextStyle(fontSize: 11)),
                            onPressed: () {
                              _ctrl.text = s;
                              _runAnalysis();
                            },
                          ))
                      .toList(),
                ),
                const SizedBox(height: 12),
                SizedBox(
                  width: double.infinity,
                  child: FilledButton.icon(
                    onPressed: _busy ? null : _runAnalysis,
                    style: FilledButton.styleFrom(
                      backgroundColor: FilmNabziPalette.coral,
                      foregroundColor: Colors.white,
                      padding: const EdgeInsets.symmetric(vertical: 13),
                    ),
                    icon: _busy
                        ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2, color: Colors.white))
                        : const Icon(Icons.monitor_heart_rounded),
                    label: Text(_busy ? 'Hesaplanıyor...' : 'Duygu ve Nabız Analiz Et'),
                  ),
                ),
              ],
            ),
          ),
        ),
        if (_error != null) ...[
          const SizedBox(height: 12),
          Card(
            color: FilmNabziPalette.coral.withValues(alpha: 0.14),
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Text(_error!, style: const TextStyle(color: FilmNabziPalette.coral, fontWeight: FontWeight.w600)),
            ),
          ),
        ],
        if (res != null) ...[
          const SizedBox(height: 14),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                    children: [
                      Chip(
                        avatar: Icon(Icons.circle, size: 11, color: _labelColor(res.label)),
                        label: Text(res.label, style: const TextStyle(fontWeight: FontWeight.w800)),
                      ),
                      Text(
                        '${_langText(res.lang)} · ${res.latencyMs} ms',
                        style: const TextStyle(fontSize: 11.5),
                      ),
                    ],
                  ),
                  const SizedBox(height: 8),
                  Text('Olumlu olasılığı: %${(res.posProb * 100).toStringAsFixed(1)} · Güven: %${(res.confidence * 100).toStringAsFixed(1)}',
                      style: const TextStyle(fontWeight: FontWeight.w600)),
                  const SizedBox(height: 6),
                  ClipRRect(
                    borderRadius: BorderRadius.circular(8),
                    child: LinearProgressIndicator(
                      value: res.posProb,
                      minHeight: 10,
                      color: _labelColor(res.label),
                      backgroundColor: Colors.grey.withValues(alpha: 0.25),
                    ),
                  ),
                  if (res.ironyWarning) ...[
                    const SizedBox(height: 12),
                    Container(
                      padding: const EdgeInsets.all(11),
                      decoration: BoxDecoration(
                        color: FilmNabziPalette.amber.withValues(alpha: 0.16),
                        borderRadius: BorderRadius.circular(12),
                        border: Border.all(color: FilmNabziPalette.amber),
                      ),
                      child: Row(
                        children: [
                          const Icon(Icons.warning_amber_rounded, color: FilmNabziPalette.amber),
                          const SizedBox(width: 8),
                          Expanded(child: Text(res.ironyReason ?? 'İroni / yön değişimi uyarısı.', style: const TextStyle(fontSize: 12.2))),
                        ],
                      ),
                    ),
                  ],
                ],
              ),
            ),
          ),
          const SizedBox(height: 12),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text('Duygu Nabzı (Kelime Kelime Değişim)', style: TextStyle(fontWeight: FontWeight.w700, fontSize: 15)),
                  const SizedBox(height: 4),
                  const Text('Tek yönlü LSTM modelinin her yeni kelime geldiğinde olumlu olasılığını nasıl güncellediği.', style: TextStyle(fontSize: 11.8)),
                  const SizedBox(height: 12),
                  AnimatedPulseChart(tokens: res.pulseTokens, probs: res.pulseProbs),
                ],
              ),
            ),
          ),
          const SizedBox(height: 12),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text('Kararı Etkileyen Kelimeler', style: TextStyle(fontWeight: FontWeight.w700, fontSize: 15)),
                  const SizedBox(height: 4),
                  const Text('Kelime çıkarıldığında olasılıktaki değişim (+ olumlu yönlü, - olumsuz yönlü).', style: TextStyle(fontSize: 11.5)),
                  const SizedBox(height: 10),
                  Wrap(
                    spacing: 7,
                    runSpacing: 7,
                    children: res.effectiveTokens.map((t) {
                      final isPos = t.delta >= 0;
                      final col = isPos ? FilmNabziPalette.tealBright : FilmNabziPalette.coral;
                      return Container(
                        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
                        decoration: BoxDecoration(
                          color: col.withValues(alpha: 0.14),
                          borderRadius: BorderRadius.circular(18),
                          border: Border.all(color: col.withValues(alpha: 0.5)),
                        ),
                        child: Text(
                          '${t.token} (${isPos ? '+' : ''}${(t.delta * 100).toStringAsFixed(1)}%)',
                          style: TextStyle(fontSize: 11.5, fontWeight: FontWeight.w600, color: col),
                        ),
                      );
                    }).toList(),
                  ),
                ],
              ),
            ),
          ),
        ],
      ],
    );
  }
}
