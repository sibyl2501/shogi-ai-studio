/* Finderから同梱Pythonを起動する、小さなネイティブ実行ファイルです。 */
#include <mach-o/dyld.h>
#include <sys/stat.h>
#include <unistd.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* アプリのフォルダ場所を探し、記録先を準備してからPythonの画面プログラムを起動します。 */
int main(void) {
    char executable[PATH_MAX], project[PATH_MAX], pattern[PATH_MAX * 2];
    uint32_t length = sizeof(executable);
    if (_NSGetExecutablePath(executable, &length) != 0 || !realpath(executable, project)) return 1;
    /* <project>/将棋AI.app/Contents/MacOS/将棋AI から4階層さかのぼってプロジェクトルートを得ます。 */
    for (int i = 0; i < 4; ++i) {
        char *slash = strrchr(project, '/');
        if (!slash) return 2;
        *slash = '\0';
    }
    if (chdir(project) != 0) return 3;
    mkdir("reports", 0755);
    freopen("reports/app.log", "a", stdout);
    freopen("reports/app.log", "a", stderr);
    char packages[PATH_MAX * 3];
    snprintf(packages, sizeof(packages), "%s", project);
    setenv("PYTHONPATH", packages, 1);
    setenv("PYTHONUNBUFFERED", "1", 1);
    setenv("OMP_NUM_THREADS", "2", 1);
    snprintf(pattern, sizeof(pattern), "%s/.venv/bin/python", project);
    if (access(pattern, X_OK) != 0) {
        const char *home = getenv("HOME");
        if (home) {
            snprintf(pattern, sizeof(pattern), "%s/.local/share/shogi-ai-studio/venv/bin/python", home);
        }
    }
    execl(pattern, pattern, "-m", "src.main", (char *)NULL);
    perror("Pythonを起動できません");
    return 5;
}
