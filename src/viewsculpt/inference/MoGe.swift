import Foundation
import CoreML

func require(_ ok:Bool,_ msg:String) throws {
    if !ok {throw NSError(domain:"MoGe",code:1,userInfo:[NSLocalizedDescriptionKey:msg])}
}
func floats(_ arr:MLMultiArray, _ channels:Int, _ side:Int) throws -> Data {
    let shape=arr.shape.map{$0.intValue}
    try require(arr.dataType == .float32 && shape.suffix(2)==[side,side] && arr.count==channels*side*side,"Unexpected output shape or type: \(shape)")
    let s=arr.strides.map{$0.intValue}
    let p=arr.dataPointer.assumingMemoryBound(to:Float.self)
    var out=[Float]();out.reserveCapacity(arr.count)
    for c in 0..<channels {
        let base=channels==1 ? 0 : c*s[s.count-3]
        for y in 0..<side {
            let start=base+y*s[s.count-2]
            for x in 0..<side {out.append(p[start+x*s.last!])}
        }
    }
    try require(out.allSatisfy{$0.isFinite},"Nonfinite result")
    return out.withUnsafeBytes{Data($0)}
}
func main() throws {
    let args=CommandLine.arguments
    if args.count==2 && args[1]=="test" {
        let a=try MLMultiArray(shape:[1,3,2,2],dataType:.float32)
        for i in 0..<12 {a[i]=NSNumber(value:i)}
        let b=try floats(a,3,2)
        try require(b==Array(0..<12).map{Float($0)}.withUnsafeBytes{Data($0)},"Bad tensor")
        print("MoGe tensor OK");return
    }
    try require(args.count==4,"Model, raw input, output directory")
    let url=URL(fileURLWithPath:args[1])
    let start=Date()
    let path=try MLModel.compileModel(at:url)
    defer{try? FileManager.default.removeItem(at:path)}
    let cfg=MLModelConfiguration()
    cfg.computeUnits = .cpuAndGPU
    if #available(macOS 15,*) {cfg.functionName="square"}
    let model=try MLModel(contentsOf:path,configuration:cfg)
    let desc=model.modelDescription.inputDescriptionsByName
    guard let key=desc.keys.first,desc.count==1 else {throw NSError(domain:"Missing input",code:2)}
    let a=try MLMultiArray(shape:[1,3,840,840],dataType:.float32)
    let bytes=try Data(contentsOf:URL(fileURLWithPath:args[2]))
    try require(bytes.count==a.count*4,"Expected 840x840 CHW")
    bytes.copyBytes(to:a.dataPointer.assumingMemoryBound(to:UInt8.self),count:bytes.count)
    let input=try MLDictionaryFeatureProvider(dictionary:[key:MLFeatureValue(multiArray:a)])
    print("setup seconds",Date().timeIntervalSince(start))
    for i in 0..<1 {
        try autoreleasepool {
            let t=Date()
            let y=try model.prediction(from:input)
            print("run",i,Date().timeIntervalSince(t))
            if i==0 {
                for name in ["normal","points","mask"] {
                    guard let v=y.featureValue(for:name)?.multiArrayValue else {throw NSError(domain:"Missing "+name,code:3)}
                    try floats(v,name=="mask" ? 1 : 3,960).write(to:URL(fileURLWithPath:args[3]).appendingPathComponent(name))
                }
            }
        }
    }
}
do {try main()} catch {print(error);exit(1)}
