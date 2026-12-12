// Compile with /main:DirectInstallerResumeFixture. Only fixture data and local
// transaction helpers are used. Never call Program.Main, Run, Fetch or Chunk.
using System;
using System.Collections.Generic;
using System.IO;
using System.Web.Script.Serialization;

static class DirectInstallerResumeFixture
{
    static string app, stage;
    static Release release;
    static Installer installer;
    static bool cancelled;
    static long progress;
    static Action onCheck;

    static void Require(bool condition)
    {
        if (!condition) throw new Exception("Unexpected fixture state");
    }

    static List<FileEntry> Pending(long bytes)
    {
        long done;
        List<FileEntry> result = installer.PendingFiles(release, out done);
        Require(done == bytes);
        return result;
    }

    static void ExpectProblem(Action run)
    {
        try { run(); }
        catch (Problem) { return; }
        throw new Exception("Expected rejection");
    }

    static void ChangeLayout(bool toFolder)
    {
        FileEntry empty = release.Files.Find(e => e.Path == "_internal/empty");
        string path = Path.Combine(stage, empty.Path);
        File.Delete(path);
        if (toFolder)
        {
            File.WriteAllText(path, "obsolete");
            empty.Path += "/nested/file";
        }
        else
        {
            Directory.CreateDirectory(Path.Combine(path, "nested"));
            File.WriteAllText(Path.Combine(path, "nested/file"), "obsolete");
        }
        List<FileEntry> todo = Pending(release.TotalBytes);
        Require(todo.Count == 1 && todo[0] == empty);
        installer.WriteFile(release, empty, count => { throw new Exception("Nonempty"); });
        Require(Pending(release.TotalBytes).Count == 0);
        Require(File.ReadAllText(Path.Combine(stage, "_internal/data.txt")) == "sample");
    }

    static void ChangedAfterReuse()
    {
        Require(Pending(release.TotalBytes).Count == 0);
        string file = Path.Combine(stage, "LayeredHuman.exe");
        File.WriteAllText(file, "changed"); // same size
        ExpectProblem(() => installer.Finish(release, false));
        Require(!Directory.Exists(app) && File.Exists(Path.Combine(stage, ".verified")));
        Require(Pending(release.TotalBytes - 7)[0].Path == "LayeredHuman.exe");
    }

    static void VersionMismatch(Dictionary<string, object> packs)
    {
        // A new manifest with intact hashes for the old VERSION must fail.
        string wrong = release.ManifestJson.Replace("4.0.15", "4.0.16");
        release = new Release { Version = "4.0.16", Tag = "v4.0.16" };
        Installer.ReadManifest(release, packs, System.Text.Encoding.UTF8.GetBytes(wrong));
        Require(Pending(release.TotalBytes).Count == 0);
        ExpectProblem(() => installer.Finish(release, false));
        Require(!Directory.Exists(app));
    }

    static void InterruptedWrite()
    {
        FileEntry empty = release.Files.Find(e => e.Path == "_internal/empty");
        string path = Path.Combine(stage, empty.Path);
        File.WriteAllText(path, "previous");
        string digest = empty.Sha256;
        empty.Sha256 = new string('0', 64);
        ExpectProblem(() => installer.WriteFile(release, empty, count => { }));
        Require(File.ReadAllText(path) == "previous");
        empty.Sha256 = digest;
        installer.WriteFile(release, empty, count => { });
        Require(Pending(release.TotalBytes).Count == 0);
    }

    static void CancelResume()
    {
        Require(Pending(release.TotalBytes).Count == 0);
        onCheck = () => cancelled = true;
        ExpectProblem(() => installer.Finish(release, false));
        Require(!Directory.Exists(app) && File.Exists(Path.Combine(stage, ".verified")));
        cancelled = false;
        onCheck = null;
        Require(Pending(release.TotalBytes).Count == 0);
        installer.Finish(release, false);
        Require(progress == release.TotalBytes && !Directory.Exists(stage));
        foreach (string name in new[] { "LayeredHuman.exe", "AnatomyExplorer.exe" })
            Require(File.ReadAllText(Path.Combine(app, name)) == "fixture");
        foreach (string name in new[] { Program.PublicManifest, Program.LegacyManifest })
            Require(File.Exists(Path.Combine(app, name)));
    }

    static void Unowned()
    {
        File.Delete(Path.Combine(stage, ".verified"));
        ExpectProblem(() => Pending(0));
        Require(!File.Exists(Path.Combine(stage, ".verified")));
        Require(File.ReadAllText(Path.Combine(stage, "LayeredHuman.exe")) == "fixture");
    }

    static void Promote(string mode)
    {
        Directory.CreateDirectory(app);
        File.WriteAllText(Path.Combine(app, "AnatomyExplorer.exe"), "working");
        File.WriteAllText(Path.Combine(app, Program.LegacyManifest), "{}");
        Directory.CreateDirectory(app + ".old");
        File.WriteAllText(Path.Combine(app + ".old", "keep"), "keep");
        try
        {
            installer.Promote(true, (from, to) => {
                if (from == stage && mode != "success")
                {
                    if (mode == "blocked") Directory.CreateDirectory(app);
                    throw new IOException("fixture");
                }
                Directory.Move(from, to);
            });
            Require(mode == "success");
            Require(File.ReadAllText(Path.Combine(app, "LayeredHuman.exe")) == "fixture");
        }
        catch (IOException)
        {
            Require(mode == "rollback" && File.ReadAllText(Path.Combine(app, "AnatomyExplorer.exe")) == "working");
        }
        catch (Problem e)
        {
            string[] backups = Directory.GetDirectories(Path.GetDirectoryName(app), "LH-old-*");
            Require(mode == "blocked" && backups.Length == 1 && e.Message.Contains(backups[0]));
            Require(File.ReadAllText(Path.Combine(backups[0], "AnatomyExplorer.exe")) == "working");
        }
        Require(File.ReadAllText(Path.Combine(app + ".old", "keep")) == "keep");
    }

    public static int Main(string[] args)
    {
        string seed = Path.GetFullPath(args[0]);
        string root = Path.Combine(Path.GetTempPath(), Path.GetRandomFileName());
        if (Directory.Exists(root)) throw new IOException();
        Directory.CreateDirectory(root);
        int failures = 0;
        foreach (string name in new[] { "file-to-folder", "folder-to-file", "changed-after-reuse", "interrupted",
                                        "unowned", "cancel-resume", "rollback", "blocked", "success",
                                        "version-mismatch", "invalid-mode", "linked-conflict" })
        {
            app = Path.Combine(root, name);
            stage = app + ".partial";
            string source = Path.Combine(seed, "app.partial");
            Directory.CreateDirectory(Path.Combine(stage, "_internal"));
            foreach (string path in Directory.GetFiles(source, "*", SearchOption.AllDirectories))
                File.Copy(path, Path.Combine(stage, path.Substring(source.Length + 1)));
            release = new Release { Version = "4.0.15", Tag = "v4.0.15" };
            var packs = new JavaScriptSerializer().Deserialize<Dictionary<string, object>>(
                File.ReadAllText(Path.Combine(seed, "fixture-packs.json")));
            Installer.ReadManifest(release, packs, File.ReadAllBytes(Path.Combine(seed, "feed", Program.PublicManifest)));
            cancelled = false;
            onCheck = null;
            progress = 0;
            installer = new Installer(app, null, false, () => cancelled, (done, total, note) => {
                Require(done >= progress && done <= total);
                progress = done;
                if (onCheck != null) onCheck();
            });
            try
            {
                switch (name)
                {
                    case "file-to-folder": ChangeLayout(true); break;
                    case "folder-to-file": ChangeLayout(false); break;
                    case "changed-after-reuse": ChangedAfterReuse(); break;
                    case "interrupted": InterruptedWrite(); break;
                    case "version-mismatch": VersionMismatch(packs); break;
                    case "linked-conflict":
                        var linked = new Installer(Path.Combine(seed, "linked"), null, false, () => false, (a, b, c) => { });
                        long ignored;
                        ExpectProblem(() => linked.PendingFiles(release, out ignored));
                        Require(File.ReadAllText(Path.Combine(seed, "other", "keep")) == "keep");
                        break;
                    case "invalid-mode":
                        string bad = release.ManifestJson.Replace("\"mode\":420", "\"mode\":777");
                        Require(bad != release.ManifestJson);
                        var test = new Release { Version = release.Version, Tag = release.Tag };
                        ExpectProblem(() => Installer.ReadManifest(test, packs, System.Text.Encoding.UTF8.GetBytes(bad)));
                        break;
                    case "cancel-resume": CancelResume(); break;
                    case "unowned": Unowned(); break;
                    default: Promote(name); break;
                }
                Console.WriteLine("PASS " + name);
            }
            catch (Exception e) { ++failures; Console.WriteLine("FAIL " + name + " " + e.Message); }
        }
        Require(Path.GetDirectoryName(Path.GetFullPath(root)) == Path.GetTempPath().TrimEnd(Path.DirectorySeparatorChar));
        Directory.Delete(root, true);
        return failures;
    }
}
