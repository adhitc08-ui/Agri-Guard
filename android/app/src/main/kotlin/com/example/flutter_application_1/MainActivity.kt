package com.example.flutter_application_1

import io.flutter.embedding.android.FlutterActivity

import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import java.io.File
import java.util.UUID

class MainActivity : FlutterActivity() {
    override fun configureFlutterEngine(engine: FlutterEngine) {
        super.configureFlutterEngine(engine)
        MethodChannel(engine.dartExecutor.binaryMessenger, "agriguard/install").setMethodCallHandler { call, result ->
            if (call.method != "id") {
                result.notImplemented()
            } else {
                try {
                    val file = File(noBackupFilesDir, "installation")
                    if (!file.exists()) file.writeText(UUID.randomUUID().toString())
                    result.success(UUID.fromString(file.readText()).toString())
                } catch (e: Exception) {
                    result.error("storage", "Cannot access installation ID", null)
                }
            }
        }
    }
}
