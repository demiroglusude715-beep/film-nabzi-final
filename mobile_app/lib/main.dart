import 'package:flutter/material.dart';
import 'screens/analyze_screen.dart';
import 'screens/history_about_screen.dart';
import 'screens/home_screen.dart';
import 'screens/lab_games_screen.dart';
import 'screens/youtube_screen.dart';
import 'services/history_service.dart';
import 'services/sentiment_engine.dart';
import 'theme.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const FilmNabziApp());
}

class FilmNabziApp extends StatefulWidget {
  const FilmNabziApp({super.key});

  @override
  State<FilmNabziApp> createState() => _FilmNabziAppState();
}

class _FilmNabziAppState extends State<FilmNabziApp> {
  final SentimentEngine _engine = SentimentEngine();
  final HistoryService _history = HistoryService();
  bool _darkMode = true;
  bool _initializing = true;
  String? _initError;
  int _index = 0;

  @override
  void initState() {
    super.initState();
    _boot();
  }

  Future<void> _boot() async {
    try {
      await _engine.init();
      if (!mounted) return;
      setState(() => _initializing = false);
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _initError = 'Çevrimdışı model yüklenemedi: $e';
        _initializing = false;
      });
    }
  }

  @override
  void dispose() {
    _engine.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Film Nabzı',
      debugShowCheckedModeBanner: false,
      theme: buildLightTheme(),
      darkTheme: buildDarkTheme(),
      themeMode: _darkMode ? ThemeMode.dark : ThemeMode.light,
      home: _initializing
          ? const Scaffold(
              body: Center(
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    CircularProgressIndicator(),
                    SizedBox(height: 14),
                    Text('Çevrimdışı LSTM modeli yükleniyor...'),
                  ],
                ),
              ),
            )
          : _initError != null
              ? Scaffold(
                  body: Center(
                    child: Padding(
                      padding: const EdgeInsets.all(24),
                      child: Text(_initError!, textAlign: TextAlign.center),
                    ),
                  ),
                )
              : Scaffold(
                  appBar: AppBar(
                    title: const Text('Film Nabzı'),
                    actions: [
                      IconButton(
                        tooltip: 'Tema değiştir',
                        onPressed: () => setState(() => _darkMode = !_darkMode),
                        icon: Icon(_darkMode ? Icons.light_mode_rounded : Icons.dark_mode_rounded),
                      ),
                    ],
                  ),
                  body: IndexedStack(
                    index: _index,
                    children: [
                      HomeScreen(
                        engine: _engine,
                        isDark: _darkMode,
                        onToggleTheme: () => setState(() => _darkMode = !_darkMode),
                        onNavigate: (i) => setState(() => _index = i),
                      ),
                      AnalyzeScreen(engine: _engine, history: _history),
                      YouTubeScreen(engine: _engine),
                      LabGamesScreen(engine: _engine),
                      HistoryAboutScreen(engine: _engine, history: _history),
                    ],
                  ),
                  bottomNavigationBar: NavigationBar(
                    selectedIndex: _index,
                    onDestinationSelected: (i) => setState(() => _index = i),
                    destinations: const [
                      NavigationDestination(icon: Icon(Icons.home_rounded), label: 'Ana'),
                      NavigationDestination(icon: Icon(Icons.monitor_heart_rounded), label: 'Analiz'),
                      NavigationDestination(icon: Icon(Icons.play_circle_rounded), label: 'YouTube'),
                      NavigationDestination(icon: Icon(Icons.science_rounded), label: 'Lab'),
                      NavigationDestination(icon: Icon(Icons.info_rounded), label: 'Geçmiş'),
                    ],
                  ),
                ),
    );
  }
}
