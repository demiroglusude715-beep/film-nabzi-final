import 'dart:math' as math;
import 'package:flutter/material.dart';
import '../theme.dart';

class AnimatedPulseChart extends StatefulWidget {
  final List<String> tokens;
  final List<double> probs;

  const AnimatedPulseChart({
    super.key,
    required this.tokens,
    required this.probs,
  });

  @override
  State<AnimatedPulseChart> createState() => _AnimatedPulseChartState();
}

class _AnimatedPulseChartState extends State<AnimatedPulseChart>
    with SingleTickerProviderStateMixin {
  late AnimationController _ctrl;

  @override
  void initState() {
    super.initState();
    _ctrl = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 950),
    )..forward();
  }

  @override
  void didUpdateWidget(covariant AnimatedPulseChart oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.probs.length != widget.probs.length ||
        oldWidget.tokens.join(' ') != widget.tokens.join(' ')) {
      _ctrl
        ..reset()
        ..forward();
    }
  }

  @override
  void dispose() {
    _ctrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final isDark = Theme.of(context).brightness == Brightness.dark;
    if (widget.probs.isEmpty) {
      return const SizedBox(
        height: 120,
        child: Center(child: Text('Nabız grafiği için en az bir kelime girin.')),
      );
    }
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        SizedBox(
          height: 185,
          width: double.infinity,
          child: AnimatedBuilder(
            animation: _ctrl,
            builder: (context, _) {
              return CustomPaint(
                painter: _PulsePainter(
                  tokens: widget.tokens,
                  probs: widget.probs,
                  progress: Curves.easeOutCubic.transform(_ctrl.value),
                  isDark: isDark,
                ),
              );
            },
          ),
        ),
        const SizedBox(height: 6),
        Wrap(
          spacing: 12,
          children: [
            _legendDot(FilmNabziPalette.tealBright, 'Olumlu (≥0,60)'),
            _legendDot(FilmNabziPalette.amber, 'Kararsız (0,40–0,60)'),
            _legendDot(FilmNabziPalette.coral, 'Olumsuz (≤0,40)'),
          ],
        ),
      ],
    );
  }

  Widget _legendDot(Color c, String label) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Container(width: 9, height: 9, decoration: BoxDecoration(color: c, shape: BoxShape.circle)),
        const SizedBox(width: 4),
        Text(label, style: const TextStyle(fontSize: 11)),
      ],
    );
  }
}

class _PulsePainter extends CustomPainter {
  final List<String> tokens;
  final List<double> probs;
  final double progress;
  final bool isDark;

  _PulsePainter({
    required this.tokens,
    required this.probs,
    required this.progress,
    required this.isDark,
  });

  @override
  void paint(Canvas canvas, Size size) {
    const padL = 34.0;
    const padR = 14.0;
    const padT = 14.0;
    const padB = 34.0;
    final w = math.max(10.0, size.width - padL - padR);
    final h = math.max(10.0, size.height - padT - padB);

    final gridColor = isDark ? Colors.white12 : Colors.black12;
    final labelColor = isDark ? Colors.white70 : const Color(0xFF475569);

    // Horizontal threshold lines (0.0, 0.5, 1.0)
    final gridPaint = Paint()..color = gridColor..strokeWidth = 1;
    for (final v in [0.0, 0.5, 1.0]) {
      final y = padT + (1.0 - v) * h;
      canvas.drawLine(Offset(padL, y), Offset(padL + w, y), gridPaint);
      final tp = TextPainter(
        text: TextSpan(
          text: v == 0.5 ? '0,5' : (v == 1.0 ? '1,0' : '0,0'),
          style: TextStyle(color: labelColor, fontSize: 10),
        ),
        textDirection: TextDirection.ltr,
      )..layout();
      tp.paint(canvas, Offset(2, y - tp.height / 2));
    }

    // Uncertain zone band [0.40, 0.60]
    final yHi = padT + (1.0 - 0.60) * h;
    final yLo = padT + (1.0 - 0.40) * h;
    canvas.drawRect(
      Rect.fromLTRB(padL, yHi, padL + w, yLo),
      Paint()..color = FilmNabziPalette.amber.withValues(alpha: 0.10),
    );

    final n = probs.length;
    final points = <Offset>[];
    for (var i = 0; i < n; i++) {
      final x = n == 1 ? padL + w / 2 : padL + (i / (n - 1)) * w;
      final y = padT + (1.0 - probs[i]) * h;
      points.add(Offset(x, y));
    }

    final visibleFloat = (points.length - 1) * progress;
    final visibleCount = math.max(1, visibleFloat.ceil() + 1).clamp(1, points.length);

    final linePath = Path()..moveTo(points.first.dx, points.first.dy);
    for (var i = 1; i < visibleCount; i++) {
      linePath.lineTo(points[i].dx, points[i].dy);
    }

    final areaPath = Path.from(linePath)
      ..lineTo(points[visibleCount - 1].dx, padT + h)
      ..lineTo(points.first.dx, padT + h)
      ..close();

    final grad = LinearGradient(
      begin: Alignment.topCenter,
      end: Alignment.bottomCenter,
      colors: [
        FilmNabziPalette.coral.withValues(alpha: 0.28),
        FilmNabziPalette.coral.withValues(alpha: 0.0),
      ],
    ).createShader(Rect.fromLTWH(padL, padT, w, h));
    canvas.drawPath(areaPath, Paint()..shader = grad);

    canvas.drawPath(
      linePath,
      Paint()
        ..color = FilmNabziPalette.coral
        ..strokeWidth = 2.6
        ..style = PaintingStyle.stroke
        ..strokeJoin = StrokeJoin.round
        ..strokeCap = StrokeCap.round,
    );

    // Draw nodes and selected x-axis word labels
    final labelStep = n <= 8 ? 1 : (n / 6).ceil();
    for (var i = 0; i < visibleCount; i++) {
      final p = probs[i];
      final dotColor = p >= 0.60
          ? FilmNabziPalette.tealBright
          : (p <= 0.40 ? FilmNabziPalette.coral : FilmNabziPalette.amber);
      canvas.drawCircle(points[i], i == visibleCount - 1 ? 5.2 : 3.4, Paint()..color = dotColor);
      if (i % labelStep == 0 || i == n - 1) {
        final rawTok = tokens[i];
        final shortTok = rawTok.length > 9 ? '${rawTok.substring(0, 8)}…' : rawTok;
        final tp = TextPainter(
          text: TextSpan(text: shortTok, style: TextStyle(color: labelColor, fontSize: 9.5)),
          textDirection: TextDirection.ltr,
        )..layout();
        tp.paint(canvas, Offset(points[i].dx - tp.width / 2, padT + h + 8));
      }
    }
  }

  @override
  bool shouldRepaint(covariant _PulsePainter oldDelegate) =>
      oldDelegate.progress != progress || oldDelegate.probs != probs || oldDelegate.isDark != isDark;
}
