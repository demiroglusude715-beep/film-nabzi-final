import 'package:flutter/material.dart';
import '../services/history_service.dart';
import '../services/sentiment_engine.dart';
import '../theme.dart';

class HistoryAboutScreen extends StatefulWidget {
  final SentimentEngine engine;
  final HistoryService history;

  const HistoryAboutScreen({
    super.key,
    required this.engine,
    required this.history,
  });

  @override
  State<HistoryAboutScreen> createState() => _HistoryAboutScreenState();
}

class _HistoryAboutScreenState extends State<HistoryAboutScreen> {
  List<HistoryEntry> _entries = const [];

  @override
  void initState() {
    super.initState();
    _reload();
  }

  Future<void> _reload() async {
    final list = await widget.history.load();
    if (!mounted) return;
    setState(() => _entries = list);
  }

  @override
  Widget build(BuildContext context) {
    final m = widget.engine.modelMetrics;
    return ListView(
      padding: const EdgeInsets.fromLTRB(18, 12, 18, 28),
      children: [
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    ClipRRect(
                      borderRadius: BorderRadius.circular(12),
                      child: Image.asset('assets/images/logo.png', width: 46, height: 46),
                    ),
                    const SizedBox(width: 12),
                    const Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text('Film Nabzı v1.0', style: TextStyle(fontWeight: FontWeight.w800, fontSize: 16)),
                          Text('Atatürk Üniversitesi · Derin Öğrenme Final Projesi', style: TextStyle(fontSize: 11.8)),
                        ],
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 10),
                const Text('Öğrenci: Sude Demiroğlu (243303024)\nÖğretim Üyesi: Mahmut Ensar GÖKTAŞ', style: TextStyle(fontSize: 12.6, height: 1.45)),
                const Divider(height: 20),
                Text('Model: ${m['model_name'] ?? 'Embedding + Tek Yönlü LSTM (TFLite/LiteRT)'}', style: const TextStyle(fontWeight: FontWeight.w600, fontSize: 12.5)),
                const SizedBox(height: 4),
                Text(
                  'EN Test F1: ${m['en_f1'] ?? '[Colab]'} · TR Test F1: ${m['tr_f1'] ?? '[Colab]'}\n'
                  'Model boyutu: ${m['size_mb'] ?? '-'} MB · Sözlük: ${m['vocab_size'] ?? '-'} kelime',
                  style: const TextStyle(fontSize: 12.2, height: 1.4),
                ),
                if (m['note'] != null) ...[
                  const SizedBox(height: 6),
                  Text(m['note'].toString(), style: const TextStyle(fontSize: 11.2, fontStyle: FontStyle.italic)),
                ],
                const Divider(height: 20),
                const Text(
                  'Veri kaynakları: stanfordnlp/imdb (Maas vd., 2011), TFLai/turkish_movie_sentiment (CC0-1.0), '
                  'turkish-nlp-suite/beyazperde-top-300-movie-reviews (CC-BY-SA-4.0, Altinok 2023), '
                  'winvoker/HUMIR filtrelenmiş film alt kümesi (CC-BY-SA-4.0, Ucan vd. 2016). '
                  'Tüm yorum analizleri cihazda internetsiz çalışır.',
                  style: TextStyle(fontSize: 11.2, height: 1.38),
                ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 16),
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: [
            Text('Analiz Geçmişi (${_entries.length})', style: const TextStyle(fontWeight: FontWeight.w700, fontSize: 15)),
            if (_entries.isNotEmpty)
              TextButton.icon(
                onPressed: () async {
                  await widget.history.clear();
                  await _reload();
                },
                icon: const Icon(Icons.delete_outline_rounded, size: 18),
                label: const Text('Temizle'),
              ),
          ],
        ),
        if (_entries.isEmpty)
          const Card(
            child: Padding(
              padding: EdgeInsets.all(20),
              child: Text('Henüz kaydedilmiş bir analiz yok. Yorum Analizi sekmesinden ilk tahmini yapabilirsiniz.', textAlign: TextAlign.center),
            ),
          )
        else
          ..._entries.map((e) => Card(
                margin: const EdgeInsets.only(bottom: 8),
                child: ListTile(
                  title: Text(e.text, maxLines: 2, overflow: TextOverflow.ellipsis, style: const TextStyle(fontSize: 13)),
                  subtitle: Text('${e.lang.toUpperCase()} · ${e.label} (%${(e.posProb * 100).toStringAsFixed(0)} olumlu)',
                      style: TextStyle(
                        fontSize: 11.5,
                        fontWeight: FontWeight.w600,
                        color: e.label == 'Olumlu'
                            ? FilmNabziPalette.tealBright
                            : (e.label == 'Olumsuz' ? FilmNabziPalette.coral : FilmNabziPalette.amber),
                      )),
                ),
              )),
      ],
    );
  }
}
