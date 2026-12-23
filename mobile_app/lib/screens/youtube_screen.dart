import 'package:flutter/material.dart';
import '../services/sentiment_engine.dart';
import '../services/youtube_service.dart';
import '../theme.dart';

class YouTubeScreen extends StatefulWidget {
  final SentimentEngine engine;
  const YouTubeScreen({super.key, required this.engine});

  @override
  State<YouTubeScreen> createState() => _YouTubeScreenState();
}

class _YouTubeScreenState extends State<YouTubeScreen> {
  final _urlCtrl = TextEditingController();
  final _yt = YouTubeService();
  YouTubeAnalysisReport? _report;
  bool _loading = false;
  String? _error;
  String _filter = 'Tümü';

  Future<void> _fetchLive() async {
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final rep = await _yt.fetchAndAnalyzeLive(_urlCtrl.text, widget.engine);
      if (!mounted) return;
      setState(() {
        _report = rep;
        _filter = 'Tümü';
        _loading = false;
      });
    } on FormatException catch (e) {
      if (!mounted) return;
      setState(() {
        _error = e.message;
        _loading = false;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _error = 'İstek başarısız oldu: $e\nAşağıdaki kayıtlı demo analizlerini açabilirsiniz.';
        _loading = false;
      });
    }
  }

  Future<void> _loadDemo(CachedDemoVideo demo) async {
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final rep = await _yt.loadAndAnalyzeCache(demo, widget.engine);
      if (!mounted) return;
      setState(() {
        _report = rep;
        _filter = 'Tümü';
        _loading = false;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _error = 'Kayıtlı demo yüklenemedi: $e';
        _loading = false;
      });
    }
  }

  Color _sentColor(String s) {
    if (s == 'Olumlu') return FilmNabziPalette.tealBright;
    if (s == 'Olumsuz') return FilmNabziPalette.coral;
    return FilmNabziPalette.amber;
  }

  @override
  Widget build(BuildContext context) {
    final rep = _report;
    final filtered = rep == null
        ? const <YouTubeCommentItem>[]
        : rep.comments.where((c) => _filter == 'Tümü' || c.sentiment == _filter).toList();

    return ListView(
      padding: const EdgeInsets.fromLTRB(18, 12, 18, 28),
      children: [
        Card(
          child: Padding(
            padding: const EdgeInsets.all(15),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text('YouTube Bağlantısı', style: TextStyle(fontWeight: FontWeight.w700, fontSize: 15)),
                const SizedBox(height: 4),
                const Text('watch, youtu.be veya shorts linki yapıştırın. Yorum tahmini telefonda çevrimdışı yapılır.', style: TextStyle(fontSize: 11.8)),
                const SizedBox(height: 10),
                TextField(
                  controller: _urlCtrl,
                  decoration: const InputDecoration(
                    hintText: 'https://www.youtube.com/watch?v=...',
                    prefixIcon: Icon(Icons.link_rounded),
                  ),
                ),
                const SizedBox(height: 10),
                SizedBox(
                  width: double.infinity,
                  child: FilledButton.icon(
                    onPressed: _loading ? null : _fetchLive,
                    style: FilledButton.styleFrom(backgroundColor: FilmNabziPalette.amber, foregroundColor: FilmNabziPalette.midnight),
                    icon: const Icon(Icons.download_rounded),
                    label: const Text('Yorumları Çek ve Analiz Et'),
                  ),
                ),
                const SizedBox(height: 12),
                const Text('Kayıtlı Demo Videoları (Uçak modunda çalışır)', style: TextStyle(fontWeight: FontWeight.w600, fontSize: 12.2)),
                const SizedBox(height: 6),
                Wrap(
                  spacing: 6,
                  runSpacing: 6,
                  children: YouTubeService.bundledDemos
                      .map((d) => ActionChip(
                            label: Text(d.label, style: const TextStyle(fontSize: 11)),
                            onPressed: _loading ? null : () => _loadDemo(d),
                          ))
                      .toList(),
                ),
              ],
            ),
          ),
        ),
        if (_loading) ...[
          const SizedBox(height: 20),
          const Center(child: CircularProgressIndicator()),
        ],
        if (_error != null) ...[
          const SizedBox(height: 12),
          Card(
            color: FilmNabziPalette.coral.withValues(alpha: 0.14),
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Text(_error!, style: const TextStyle(color: FilmNabziPalette.coral, fontSize: 12.8)),
            ),
          ),
        ],
        if (rep != null && !_loading) ...[
          const SizedBox(height: 14),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Row(
                    children: [
                      Expanded(child: Text(rep.title, style: const TextStyle(fontWeight: FontWeight.w800, fontSize: 15.5))),
                      Chip(
                        label: Text(rep.fromCache ? 'Kayıtlı veri' : 'Canlı', style: const TextStyle(fontSize: 10.5)),
                      ),
                    ],
                  ),
                  Text('${rep.overallLabel} · ${rep.comments.length} temiz yorum (${rep.spamCount} spam elendi)',
                      style: const TextStyle(fontSize: 12.2)),
                  const SizedBox(height: 12),
                  // Stacked sentiment ratio bar
                  ClipRRect(
                    borderRadius: BorderRadius.circular(10),
                    child: SizedBox(
                      height: 18,
                      child: Row(
                        children: [
                          if (rep.posCount > 0)
                            Expanded(flex: rep.posCount, child: Container(color: FilmNabziPalette.tealBright)),
                          if (rep.uncertainCount > 0)
                            Expanded(flex: rep.uncertainCount, child: Container(color: FilmNabziPalette.amber)),
                          if (rep.negCount > 0)
                            Expanded(flex: rep.negCount, child: Container(color: FilmNabziPalette.coral)),
                        ],
                      ),
                    ),
                  ),
                  const SizedBox(height: 8),
                  Wrap(
                    spacing: 12,
                    children: [
                      Text('Olumlu: ${rep.posCount}', style: const TextStyle(color: FilmNabziPalette.tealBright, fontWeight: FontWeight.w700, fontSize: 12)),
                      Text('Kararsız: ${rep.uncertainCount}', style: const TextStyle(color: FilmNabziPalette.amber, fontWeight: FontWeight.w700, fontSize: 12)),
                      Text('Olumsuz: ${rep.negCount}', style: const TextStyle(color: FilmNabziPalette.coral, fontWeight: FontWeight.w700, fontSize: 12)),
                    ],
                  ),
                  const SizedBox(height: 8),
                  Text(
                    'Dil dağılımı: ${rep.langCounts.entries.map((e) => '${e.key.toUpperCase()}=${e.value}').join(' · ')}',
                    style: const TextStyle(fontSize: 11.5),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 12),
          // Film Karnesi (P4)
          Card(
            child: Padding(
              padding: const EdgeInsets.all(15),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text('Film Karnesi (Yön Bazlı)', style: TextStyle(fontWeight: FontWeight.w700, fontSize: 14.5)),
                  const SizedBox(height: 8),
                  ...rep.filmKarnesi.map((a) => Padding(
                        padding: const EdgeInsets.symmetric(vertical: 4),
                        child: Row(
                          children: [
                            SizedBox(width: 82, child: Text(a.aspect, style: const TextStyle(fontWeight: FontWeight.w600, fontSize: 12.5))),
                            Expanded(
                              child: a.posPct == null
                                  ? Text('Yetersiz veri (${a.count} yorum)', style: const TextStyle(fontSize: 12, fontStyle: FontStyle.italic))
                                  : Row(
                                      children: [
                                        Expanded(
                                          child: ClipRRect(
                                            borderRadius: BorderRadius.circular(6),
                                            child: LinearProgressIndicator(
                                              value: a.posPct! / 100,
                                              minHeight: 8,
                                              color: FilmNabziPalette.tealBright,
                                              backgroundColor: FilmNabziPalette.coral.withValues(alpha: 0.3),
                                            ),
                                          ),
                                        ),
                                        const SizedBox(width: 8),
                                        Text('%${a.posPct!.toStringAsFixed(0)} olumlu (${a.count})', style: const TextStyle(fontSize: 11.5)),
                                      ],
                                    ),
                            ),
                          ],
                        ),
                      )),
                ],
              ),
            ),
          ),
          const SizedBox(height: 12),
          Wrap(
            spacing: 7,
            children: ['Tümü', 'Olumlu', 'Kararsız', 'Olumsuz']
                .map((f) => ChoiceChip(
                      label: Text(f),
                      selected: _filter == f,
                      onSelected: (_) => setState(() => _filter = f),
                    ))
                .toList(),
          ),
          const SizedBox(height: 8),
          ...filtered.take(40).map((c) => Card(
                margin: const EdgeInsets.only(bottom: 8),
                child: ListTile(
                  title: Text(c.text, style: const TextStyle(fontSize: 13)),
                  subtitle: Text('${c.lang.toUpperCase()} · %${(c.posProb * 100).toStringAsFixed(0)} olumlu · ${c.sentiment}',
                      style: TextStyle(fontSize: 11.3, color: _sentColor(c.sentiment), fontWeight: FontWeight.w600)),
                ),
              )),
        ],
      ],
    );
  }
}
