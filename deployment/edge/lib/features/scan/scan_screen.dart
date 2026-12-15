import 'analysis_result.dart';

import 'dart:typed_data';

import 'package:material_ui/material_ui.dart';
import 'package:image_picker/image_picker.dart';

import '../../app/app_theme.dart';
import 'analysis_service.dart';
import 'analysis_result_screen.dart';

class ScanScreen extends StatefulWidget {
  const ScanScreen({super.key});

  @override
  State<ScanScreen> createState() => _ScanScreenState();
}

class _ScanScreenState extends State<ScanScreen> {
  final ImagePicker _picker = ImagePicker();

  XFile? _image;
  Uint8List? preview;
  final _requests = <String, String>{};
  bool _isAnalyzing = false;

  ScanMode _mode = ScanMode.disease;
  bool _picking = false;
  // Default selected crop
  String _selectedCrop = 'Tomato';

  @override
  void initState() {
    super.initState();
    _recoverLostPhoto();
  }

  Future<void> _recoverLostPhoto() async {
    try {
      final response = await _picker.retrieveLostData();
      if (response.isEmpty) return;

      final file = response.file;

      if (file != null && mounted) {
        preview = await file.readAsBytes();
        if (mounted) setState(() => _image = file);
      }
    } catch (_) {
      // Nothing to recover.
    }
  }

  Future<void> _pickImage(ImageSource source) async {
    if (_isAnalyzing || _picking) return;
    _picking = true;
    try {
      final picked = await _picker.pickImage(
        source: source,
        maxWidth: 1600,
        imageQuality: 85,
      );

      if (picked == null || !mounted) return;

      if (await picked.length() > 8388608) {
        _showMessage('Choose a photo under 8 MB.');
        return;
      }
      preview = await picked.readAsBytes();
      if (!mounted) return;
      _requests.clear();
      setState(() => _image = picked);
    } catch (_) {
      _showMessage('Could not access the camera or gallery.');
    } finally {
      _picking = false;
    }
  }

  void _showMessage(String message) {
    if (!mounted) return;

    ScaffoldMessenger.of(context)
        .showSnackBar(SnackBar(content: Text(message)));
  }

  Future<void> _analyze() async {
    if (_image == null || _isAnalyzing) return;

    setState(() => _isAnalyzing = true);

    try {
      final result = await AnalysisService.analyzeCrop(
        image: _image!,
        requestId: _requests.putIfAbsent(
          '${_mode.name}/$_selectedCrop',
          AnalysisService.newRequest,
        ),
        crop: _selectedCrop,
        mode: _mode,
      );

      if (!mounted) return;

      await Navigator.push(
        context,
        MaterialPageRoute(
          builder: (_) => AnalysisResultScreen(result: result, photo: preview!),
        ),
      );
    } catch (e) {
      _showMessage(e.toString());
    } finally {
      if (mounted) {
        setState(() => _isAnalyzing = false);
      }
    }
  }

  void _clear() {
    if (_isAnalyzing) return;

    setState(() => _image = null);
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Crop Scanner')),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(20),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              DropdownButtonFormField<ScanMode>(
                initialValue: _mode,
                isExpanded: true,
                decoration: InputDecoration(
                  labelText: 'Scan mode',
                  filled: true,
                  fillColor: AppTheme.lightGreen,
                  prefixIcon: const Icon(
                    Icons.document_scanner_outlined,
                    color: AppTheme.primaryGreen,
                  ),
                  border: OutlineInputBorder(
                    borderRadius: BorderRadius.circular(12),
                  ),
                ),
                items: ScanMode.values
                    .map(
                      (m) => DropdownMenuItem(value: m, child: Text(m.title)),
                    )
                    .toList(),
                onChanged: _isAnalyzing
                    ? null
                    : (m) {
                        if (m != null) {
                          setState(() {
                            _mode = m;
                            if (!m.crops.contains(_selectedCrop)) {
                              _selectedCrop = m.crops.first;
                            }
                          });
                        }
                      },
              ),
              const SizedBox(height: 15),

              const Text(
                'Select Your Crop',
                style: TextStyle(
                  fontSize: 19,
                  fontWeight: FontWeight.bold,
                  color: AppTheme.darkGreen,
                ),
              ),

              const SizedBox(height: 10),

              // Crop selection dropdown
              DropdownButtonFormField<String>(
                key: ValueKey(_mode),
                initialValue: _selectedCrop,
                decoration: InputDecoration(
                  prefixIcon: const Icon(
                    Icons.grass,
                    color: AppTheme.primaryGreen,
                  ),
                  filled: true,
                  fillColor: AppTheme.lightGreen,
                  border: OutlineInputBorder(
                    borderRadius: BorderRadius.circular(12),
                  ),
                  enabledBorder: OutlineInputBorder(
                    borderRadius: BorderRadius.circular(12),
                    borderSide: const BorderSide(color: Color(0xFFBBD4BD)),
                  ),
                ),
                items: _mode.crops.map((crop) {
                  return DropdownMenuItem<String>(
                    value: crop,
                    child: Text(crop),
                  );
                }).toList(),
                onChanged: _isAnalyzing
                    ? null
                    : (value) {
                        if (value != null) {
                          setState(() {
                            _selectedCrop = value;
                          });
                        }
                      },
              ),

              const SizedBox(height: 25),

              if (_image == null) ...[
                const Icon(
                  Icons.document_scanner_outlined,
                  size: 90,
                  color: AppTheme.primaryGreen,
                ),

                const SizedBox(height: 24),

                const Text(
                  'Scan Your Crop',
                  textAlign: TextAlign.center,
                  style: TextStyle(fontSize: 26, fontWeight: FontWeight.bold),
                ),

                const SizedBox(height: 12),

                Text(
                  _mode == ScanMode.pest
                      ? 'Take a clear close-up of the insect.'
                      : 'Take a clear photo of the affected leaf.',
                  textAlign: TextAlign.center,
                  style: const TextStyle(fontSize: 16, color: Colors.grey),
                ),

                const SizedBox(height: 36),
              ] else ...[
                ClipRRect(
                  borderRadius: BorderRadius.circular(18),
                  child: AspectRatio(
                    aspectRatio: 4 / 3,
                    child: Image.memory(
                      preview!,
                      fit: BoxFit.contain,
                      errorBuilder: (_, _, _) => const Center(
                        child: Text(
                          "Cannot preview this photo. Choose another image.",
                        ),
                      ),
                    ),
                  ),
                ),

                const SizedBox(height: 16),

                FilledButton.icon(
                  onPressed: _isAnalyzing ? null : _analyze,
                  icon: _isAnalyzing
                      ? const SizedBox(
                          width: 20,
                          height: 20,
                          child: CircularProgressIndicator(strokeWidth: 2),
                        )
                      : const Icon(Icons.search),
                  label: Text(
                    _isAnalyzing
                        ? 'Preparing model and scanning...'
                        : 'Analyze crop',
                  ),
                ),

                const SizedBox(height: 10),

                TextButton(
                  onPressed: _isAnalyzing ? null : _clear,
                  child: const Text('Remove photo'),
                ),

                const SizedBox(height: 20),
              ],

              FilledButton.icon(
                onPressed: _isAnalyzing
                    ? null
                    : () => _pickImage(ImageSource.camera),
                icon: const Icon(Icons.camera_alt),
                label: Text(_image == null ? 'Take a Photo' : 'Retake Photo'),
              ),

              const SizedBox(height: 14),

              OutlinedButton.icon(
                onPressed: _isAnalyzing
                    ? null
                    : () => _pickImage(ImageSource.gallery),
                icon: const Icon(Icons.photo_library_outlined),
                label: const Text('Choose from Gallery'),
              ),

              const SizedBox(height: 30),

              Container(
                padding: const EdgeInsets.all(16),
                decoration: BoxDecoration(
                  color: AppTheme.lightGreen,
                  borderRadius: BorderRadius.circular(12),
                ),
                child: const Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Icon(Icons.lightbulb_outline, color: AppTheme.primaryGreen),
                    SizedBox(width: 12),
                    Expanded(
                      child: Text(
                        'Tip: Photograph in daylight and keep '
                        'the affected area clearly visible.',
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
