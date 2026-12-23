import 'package:flutter/material.dart';
import '../theme.dart';
import '../services/sentiment_engine.dart';

class HomeScreen extends StatelessWidget {
  final SentimentEngine engine;
  final bool isDark;
  final VoidCallback onToggleTheme;
  final ValueChanged<int> onNavigate;

  const HomeScreen({
    super.key,
    required this.engine,
    required this.isDark,
    required this.onToggleTheme,
    required this.onNavigate,
  });

  @override
  Widget build(BuildContext context) {
    final metrics = engine.modelMetrics;
    final enF1 = metrics['en_f1']?.toString() ?? '[Colab]';
    final trF1 = metrics['tr_f1']?.toString() ?? '[Colab]';

    return ListView(
      padding: const EdgeInsets.fromLTRB(18, 12, 18, 28),
      children: [
        // Hero card
        Container(
          padding: const EdgeInsets.all(20),
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(24),
            gradient: const LinearGradient(
              colors: [FilmNabziPalette.midnight, Color(0xFF1F3558)],
              begin: Alignment.topLeft,
              end: Alignment.bottomRight,
            ),
          ),
          child: Row(
            children: [
              ClipRRect(
                borderRadius: BorderRadius.circular(18),
                child: Image.asset('assets/images/logo.png', width: 72, height: 72, fit: BoxFit.cover),
              ),
              const SizedBox(width: 16),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text(
                      'Film Nabzı',
                      style: TextStyle(color: Colors.white, fontSize: 24, fontWeight: FontWeight.w800),
                    ),
                    const SizedBox(height: 4),
                    const Text(
                      'Çevrimdışı TR/EN film yorumu duygu analizi ve kelime bazlı duygu nabzı',
                      style: TextStyle(color: Color(0xFFD7E1EE), fontSize: 12.5, height: 1.35),
                    ),
                    const SizedBox(height: 10),
                    Wrap(
                      spacing: 8,
                      children: [
                        _pill('Çevrimdışı LiteRT', FilmNabziPalette.tealBright),
                        _pill('TR + EN LSTM', FilmNabziPalette.amber),
                      ],
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
        const SizedBox(height: 16),

        // Quick metric strip
        Row(
          children: [
            Expanded(child: _statTile(context, 'EN Test F1', enF1, FilmNabziPalette.tealBright)),
            const SizedBox(width: 10),
            Expanded(child: _statTile(context, 'TR Test F1', trF1, FilmNabziPalette.coral)),
            const SizedBox(width: 10),
            Expanded(child: _statTile(context, 'Mod', 'Uçak Modu', FilmNabziPalette.amber)),
          ],
        ),
        const SizedBox(height: 20),

        Text('Hızlı İşlemler', style: Theme.of(context).textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w700)),
        const SizedBox(height: 10),

        _actionCard(
          context,
          icon: Icons.monitor_heart_rounded,
          accent: FilmNabziPalette.coral,
          title: 'Yorum Analizi ve Duygu Nabzı',
          subtitle: 'İnternetsiz tek yönlü LSTM ile anlık karar, nabız çizgisi ve etkili kelimeler',
          onTap: () => onNavigate(1),
        ),
        const SizedBox(height: 10),
        _actionCard(
          context,
          icon: Icons.play_circle_fill_rounded,
          accent: FilmNabziPalette.amber,
          title: 'YouTube Yorum Analizi',
          subtitle: 'watch, youtu.be ve shorts linkleri veya kayıtlı demo fragmanlar + Film Karnesi',
          onTap: () => onNavigate(2),
        ),
        const SizedBox(height: 10),
        _actionCard(
          context,
          icon: Icons.science_rounded,
          accent: FilmNabziPalette.tealBright,
          title: 'Deney Laboratuvarı',
          subtitle: 'Modeli kandır oyunu ve kelimeyi değiştirerek canlı nabız gözlemi',
          onTap: () => onNavigate(3),
        ),
        const SizedBox(height: 10),
        _actionCard(
          context,
          icon: Icons.history_rounded,
          accent: const Color(0xFF64748B),
          title: 'Geçmiş ve Hakkında',
          subtitle: 'Kaydedilen analizler, gerçek model metrikleri ve proje künyesi',
          onTap: () => onNavigate(4),
        ),
        const SizedBox(height: 14),
        OutlinedButton.icon(
          onPressed: onToggleTheme,
          icon: Icon(isDark ? Icons.light_mode_rounded : Icons.dark_mode_rounded),
          label: Text(isDark ? 'Açık temaya geç' : 'Koyu temaya geç'),
        ),
      ],
    );
  }

  Widget _pill(String text, Color color) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 3),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.2),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: color.withValues(alpha: 0.55)),
      ),
      child: Text(text, style: TextStyle(color: color, fontSize: 10.5, fontWeight: FontWeight.w700)),
    );
  }

  Widget _statTile(BuildContext context, String label, String value, Color accent) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.symmetric(vertical: 12, horizontal: 10),
        child: Column(
          children: [
            Text(value, style: TextStyle(fontWeight: FontWeight.w800, fontSize: 15, color: accent)),
            const SizedBox(height: 3),
            Text(label, style: const TextStyle(fontSize: 11), textAlign: TextAlign.center),
          ],
        ),
      ),
    );
  }

  Widget _actionCard(
    BuildContext context, {
    required IconData icon,
    required Color accent,
    required String title,
    required String subtitle,
    required VoidCallback onTap,
  }) {
    return Card(
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: onTap,
        child: Padding(
          padding: const EdgeInsets.all(15),
          child: Row(
            children: [
              Container(
                padding: const EdgeInsets.all(11),
                decoration: BoxDecoration(
                  color: accent.withValues(alpha: 0.14),
                  borderRadius: BorderRadius.circular(14),
                ),
                child: Icon(icon, color: accent, size: 25),
              ),
              const SizedBox(width: 14),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(title, style: const TextStyle(fontWeight: FontWeight.w700, fontSize: 15)),
                    const SizedBox(height: 3),
                    Text(subtitle, style: const TextStyle(fontSize: 12.2, height: 1.3)),
                  ],
                ),
              ),
              const Icon(Icons.chevron_right_rounded),
            ],
          ),
        ),
      ),
    );
  }
}
