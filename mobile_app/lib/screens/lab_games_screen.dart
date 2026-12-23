import 'package:flutter/material.dart';
import '../services/sentiment_engine.dart';
import '../theme.dart';
import '../widgets/pulse_chart.dart';

/// Combines P4 bonus interactive screens: "Modeli Kandır" and "Kelimeyi Değiştir".
class LabGamesScreen extends StatefulWidget {
  final SentimentEngine engine;
  const LabGamesScreen({super.key, required this.engine});

  @override
  State<LabGamesScreen> createState() => _LabGamesScreenState();
}

class _LabGamesScreenState extends State<LabGamesScreen> {
  // Tab 0: Modeli kandır | Tab 1: Kelimeyi değiştir
  int _mode = 0;

  // Modeli kandır state
  String _intendedLabel = 'Olumsuz';
  final _trickCtrl = TextEditingController(text: 'Harika bir uyku ilacıydı, 2 saat boyunca mışıl mışıl uyudum.');
  int _score = 0;
  int _attempts = 0;
  SentimentAnalysis? _trickResult;

  // Kelimeyi değiştir state
  final List<String> _words = ['film', 'başta', 'sıkıcı', 'ama', 'sonu', 'harika', 'olmuş'];
  int _selectedWordIdx = 2;
  SentimentAnalysis? _swapResult;

  static const _swapSuggestions = [
    'harika', 'berbat', 'efsane', 'sıkıcı', 'kötü', 'mükemmel', 'vasat', 'değil',
    'great', 'boring', 'awful', 'brilliant', '👍', '🤮', '😴', '🔥',
  ];

  @override
  void initState() {
    super.initState();
    _recomputeSwap();
  }

  void _checkTrick() {
    final txt = _trickCtrl.text.trim();
    if (txt.isEmpty) return;
    final res = widget.engine.analyze(txt, computeImpacts: false);
    final fooled = res.label != _intendedLabel && res.label != 'Kararsız';
    setState(() {
      _trickResult = res;
      _attempts++;
      if (fooled) _score++;
    });
  }

  void _recomputeSwap() {
    final joined = _words.join(' ');
    _swapResult = widget.engine.analyze(joined, computeImpacts: false);
  }

  @override
  Widget build(BuildContext context) {
    return ListView(
      padding: const EdgeInsets.fromLTRB(18, 12, 18, 28),
      children: [
        SegmentedButton<int>(
          segments: const [
            ButtonSegment(value: 0, icon: Icon(Icons.psychology_rounded), label: Text('Modeli Kandır')),
            ButtonSegment(value: 1, icon: Icon(Icons.swap_horiz_rounded), label: Text('Kelimeyi Değiştir')),
          ],
          selected: {_mode},
          onSelectionChanged: (s) => setState(() => _mode = s.first),
        ),
        const SizedBox(height: 14),
        if (_mode == 0) _buildTrickTab() else _buildSwapTab(),
      ],
    );
  }

  Widget _buildTrickTab() {
    final res = _trickResult;
    final fooled = res != null && res.label != _intendedLabel && res.label != 'Kararsız';
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                const Text('LSTM Modelini Kandırmayı Dene', style: TextStyle(fontWeight: FontWeight.w800, fontSize: 15)),
                Chip(label: Text('Skor: $_score / $_attempts')),
              ],
            ),
            const SizedBox(height: 6),
            const Text('İroni, dolaylı anlatım veya çift olumsuzluk yazıp gerçek niyetini seç.', style: TextStyle(fontSize: 12)),
            const SizedBox(height: 10),
            Wrap(
              spacing: 8,
              children: ['Olumlu', 'Olumsuz']
                  .map((lbl) => ChoiceChip(
                        label: Text('Gerçek niyet: $lbl'),
                        selected: _intendedLabel == lbl,
                        onSelected: (_) => setState(() => _intendedLabel = lbl),
                      ))
                  .toList(),
            ),
            const SizedBox(height: 10),
            TextField(
              controller: _trickCtrl,
              minLines: 2,
              maxLines: 4,
              decoration: const InputDecoration(hintText: 'Kandırıcı bir film yorumu yaz...'),
            ),
            const SizedBox(height: 10),
            SizedBox(
              width: double.infinity,
              child: FilledButton(
                onPressed: _checkTrick,
                style: FilledButton.styleFrom(backgroundColor: FilmNabziPalette.coral, foregroundColor: Colors.white),
                child: const Text('Modele Sor'),
              ),
            ),
            if (res != null) ...[
              const SizedBox(height: 12),
              Container(
                width: double.infinity,
                padding: const EdgeInsets.all(12),
                decoration: BoxDecoration(
                  color: (fooled ? FilmNabziPalette.amber : FilmNabziPalette.tealBright).withValues(alpha: 0.16),
                  borderRadius: BorderRadius.circular(12),
                ),
                child: Text(
                  fooled
                      ? 'Modeli kandırdın! Gerçek: $_intendedLabel, model tahmini: ${res.label} (%${(res.posProb * 100).toStringAsFixed(1)} olumlu).'
                      : 'Model tahmini: ${res.label} (%${(res.posProb * 100).toStringAsFixed(1)} olumlu). ${res.label == _intendedLabel ? "Doğru bildi!" : "Kararsız kaldı."}',
                  style: const TextStyle(fontWeight: FontWeight.w600),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildSwapTab() {
    final res = _swapResult;
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text('Bir Kelimeye Dokun ve Değiştir', style: TextStyle(fontWeight: FontWeight.w800, fontSize: 15)),
            const SizedBox(height: 4),
            const Text('Değiştirdiğin anda sonuç ve Duygu Nabzı çevrimdışı olarak yenilenir.', style: TextStyle(fontSize: 12)),
            const SizedBox(height: 12),
            Wrap(
              spacing: 6,
              runSpacing: 6,
              children: List.generate(_words.length, (i) {
                final sel = i == _selectedWordIdx;
                return ChoiceChip(
                  label: Text(_words[i]),
                  selected: sel,
                  selectedColor: FilmNabziPalette.amber.withValues(alpha: 0.35),
                  onSelected: (_) => setState(() => _selectedWordIdx = i),
                );
              }),
            ),
            const SizedBox(height: 12),
            Text('Seçili "${_words[_selectedWordIdx]}" yerine koy:', style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600)),
            const SizedBox(height: 6),
            Wrap(
              spacing: 6,
              runSpacing: 6,
              children: _swapSuggestions
                  .map((w) => ActionChip(
                        label: Text(w, style: const TextStyle(fontSize: 11.5)),
                        onPressed: () {
                          setState(() {
                            _words[_selectedWordIdx] = w;
                            _recomputeSwap();
                          });
                        },
                      ))
                  .toList(),
            ),
            if (res != null) ...[
              const Divider(height: 24),
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  Text('Sonuç: ${res.label}', style: const TextStyle(fontWeight: FontWeight.w800, fontSize: 15)),
                  Text('%${(res.posProb * 100).toStringAsFixed(1)} olumlu', style: const TextStyle(fontWeight: FontWeight.w700)),
                ],
              ),
              const SizedBox(height: 10),
              AnimatedPulseChart(tokens: res.pulseTokens, probs: res.pulseProbs),
            ],
          ],
        ),
      ),
    );
  }
}
