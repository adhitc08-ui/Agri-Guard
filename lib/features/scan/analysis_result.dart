enum ScanMode {
  disease('Disease Classification', [
    'Tomato',
    'Potato',
    'Rice',
    'Wheat',
    'Maize',
    'Cotton',
  ]),
  pest('Pest Classification', ['Rice', 'Maize']);

  const ScanMode(this.title, this.crops);
  final String title;
  final List<String> crops;
}

class AnalysisResult {
  final ScanMode mode;
  final String status;
  final String crop;
  final String disease;
  final double confidence;
  final List<String> symptoms;
  final List<String> advice;
  final String disclaimer;

  const AnalysisResult({
    required this.mode,
    required this.status,
    required this.crop,
    required this.disease,
    required this.confidence,
    required this.symptoms,
    required this.advice,
    required this.disclaimer,
  });

  factory AnalysisResult.fromJson(Map<String, dynamic> json) {
    final mode = ScanMode.values.byName(json['mode'] as String);
    final score = json['confidence'];
    if (json['is_mock'] != false ||
        !mode.crops.contains(json['crop']) ||
        !['ok', 'uncertain'].contains(json['status']) ||
        score is! num ||
        !score.isFinite ||
        score < 0 ||
        score > 1 ||
        (json['disease'] as String).trim().isEmpty ||
        (json['advice'] as List).isEmpty) {
      throw const FormatException('Invalid scan response');
    }
    return AnalysisResult(
      mode: mode,
      status: score < 0.55 ? 'uncertain' : json['status'],
      crop: json['crop'],
      disease: json['disease'],
      confidence: score.toDouble(),
      symptoms: List<String>.from(json['symptoms']),
      advice: List<String>.from(json['advice']),
      disclaimer: json['disclaimer'],
    );
  }
}
