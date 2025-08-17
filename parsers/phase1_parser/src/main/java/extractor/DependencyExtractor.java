package extractor;

import java.io.FileWriter;
import java.io.IOException;
import java.io.Writer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

import com.github.javaparser.StaticJavaParser;
import com.github.javaparser.ast.CompilationUnit;
import com.github.javaparser.ast.body.ClassOrInterfaceDeclaration;
import com.github.javaparser.ast.body.MethodDeclaration;
import com.github.javaparser.ast.expr.MethodCallExpr;
import com.github.javaparser.symbolsolver.JavaSymbolSolver;
import com.github.javaparser.symbolsolver.resolution.typesolvers.CombinedTypeSolver;
import com.github.javaparser.symbolsolver.resolution.typesolvers.JavaParserTypeSolver;
import com.github.javaparser.symbolsolver.resolution.typesolvers.ReflectionTypeSolver;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;

public class DependencyExtractor {

    static class ClassInfo {
        String name;
        String packageName;
        List<String> fields = new ArrayList<>();
        List<String> methods = new ArrayList<>();
        List<String> extendsList = new ArrayList<>();
        List<String> implementsList = new ArrayList<>();
    }

    static class MethodInfo {
        String fullName;
        String name;
        String className;
        String packageName;
        String returnType;
        String params;
        String body;
        List<String> calls = new ArrayList<>();
    }

    static class CallEdge {
        String source;
        String target;

        CallEdge(String source, String target) {
            this.source = source;
            this.target = target;
        }
    }

    static List<ClassInfo> classInfos = new ArrayList<>();
    static List<MethodInfo> methodInfos = new ArrayList<>();
    static List<CallEdge> callEdges = new ArrayList<>();

    public static void main(String[] args) throws IOException {
        Path baseRoot = Paths.get("C:/Users/Saurabh/Microsplit/datasets/monoliths/Apollo");

        Files.walk(baseRoot)
            .filter(Files::isDirectory)
            .filter(p -> p.toString().endsWith("src\\main\\java") || p.toString().endsWith("src/main/java"))
            .forEach(p -> {
                System.out.println("📁 Scanning directory: " + p.toString());
                processDirectory(p);
            });

        writeJson("graphs/classesapollo.json", classInfos);
        writeJson("graphs/methodsapollo.json", methodInfos);
        writeJson("graphs/callsapollo.json", callEdges);

        System.out.println("✅ Extraction complete. Output written to graphs/*.json");
    }

    private static void processDirectory(Path srcPath) {
        try {
            CombinedTypeSolver typeSolver = new CombinedTypeSolver();
            typeSolver.add(new ReflectionTypeSolver());
            typeSolver.add(new JavaParserTypeSolver(srcPath));
            JavaSymbolSolver symbolSolver = new JavaSymbolSolver(typeSolver);
            StaticJavaParser.getConfiguration().setSymbolResolver(symbolSolver);

            Files.walk(srcPath)
                    .filter(path -> path.toString().endsWith(".java"))
                    .forEach(DependencyExtractor::processFile);
        } catch (Exception e) {
            System.err.println("⚠️ Skipping directory due to error: " + srcPath);
        }
    }

    private static void processFile(Path path) {
        try {
            CompilationUnit cu = StaticJavaParser.parse(path);

            cu.findAll(ClassOrInterfaceDeclaration.class).forEach(cls -> {
                ClassInfo classInfo = new ClassInfo();
                classInfo.name = cls.getNameAsString();
                classInfo.packageName = cu.getPackageDeclaration().map(pd -> pd.getNameAsString()).orElse("");
                cls.getFields().forEach(f -> classInfo.fields.add(f.toString()));
                cls.getMethods().forEach(m -> classInfo.methods.add(m.getDeclarationAsString()));
                cls.getExtendedTypes().forEach(ext -> classInfo.extendsList.add(ext.getNameAsString()));
                cls.getImplementedTypes().forEach(impl -> classInfo.implementsList.add(impl.getNameAsString()));
                classInfos.add(classInfo);
            });

            cu.findAll(MethodDeclaration.class).forEach(method -> {
                MethodInfo mi = new MethodInfo();
                String className = method.findAncestor(ClassOrInterfaceDeclaration.class)
                        .map(ClassOrInterfaceDeclaration::getNameAsString)
                        .orElse("UnknownClass");
                String packageName = cu.getPackageDeclaration().map(pd -> pd.getNameAsString()).orElse("");
                String methodName = method.getNameAsString();
                String returnType = method.getType().asString();
                String paramStr = method.getParameters().toString();

                mi.className = className;
                mi.packageName = packageName;
                mi.name = methodName;
                mi.returnType = returnType;
                mi.params = paramStr;
                mi.fullName = packageName + "." + className + "." + methodName +
                        (paramStr.equals("[]") ? "()" : paramStr.replace("[", "(").replace("]", ")"));
                mi.body = method.toString();

                method.findAll(MethodCallExpr.class).forEach(call -> {
                    try {
                        String called = call.resolve().getQualifiedSignature();
                        mi.calls.add(called);
                        callEdges.add(new CallEdge(mi.fullName, called));
                    } catch (Exception ignored) {}
                });
                methodInfos.add(mi);
            });

        } catch (Exception e) {
            System.err.println("⚠️ Error parsing: " + path);
        }
    }

    private static void writeJson(String filename, Object data) {
        try {
            Files.createDirectories(Paths.get("graphs"));
            Gson gson = new GsonBuilder().setPrettyPrinting().create();
            try (Writer writer = new FileWriter(filename)) {
                gson.toJson(data, writer);
            }
        } catch (IOException e) {
            e.printStackTrace();
        }
    }
}
