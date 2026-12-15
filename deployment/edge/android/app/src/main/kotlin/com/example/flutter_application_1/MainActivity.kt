package com.example.flutter_application_1
import ai.onnxruntime.*
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import java.nio.FloatBuffer
import java.util.concurrent.Executors

class MainActivity: FlutterActivity(){
 private val executor=Executors.newSingleThreadExecutor()
 private val sessions=mutableMapOf<String,OrtSession>()
 override fun configureFlutterEngine(engine:FlutterEngine){
  super.configureFlutterEngine(engine)
  MethodChannel(engine.dartExecutor.binaryMessenger,"agri/ort").setMethodCallHandler { call,result ->
   val mode=call.method
   val input=call.arguments as FloatArray
   executor.execute {
    try {
     val env=OrtEnvironment.getEnvironment()
     val session=sessions.getOrPut(mode){
      val bytes=assets.open("flutter_assets/models/$mode.onnx").use{it.readBytes()}
      OrtSession.SessionOptions().use{env.createSession(bytes,it)}
     }
     OnnxTensor.createTensor(env,FloatBuffer.wrap(input),longArrayOf(1,3,224,224)).use { tensor ->
      session.run(mapOf("image" to tensor)).use { outputs ->
       val scores=(outputs[0].value as Array<*>)[0] as FloatArray
       runOnUiThread { result.success(scores) }
      }
     }
    } catch(e:Throwable){runOnUiThread{result.error("runtime",e.message,null)}}
   }
  }
 }
 override fun onDestroy(){
  executor.execute{sessions.values.forEach{it.close()}}
  executor.shutdown()
  super.onDestroy()
 }
}
